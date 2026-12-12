"""Data loading and the training loop shared by train_sparse.py and lambda_sweep.py.

CIFAR-10 is small enough to keep on the GPU as uint8 tensors, so augmentation (random crop
with 4 px zero padding + horizontal flip, same as the huyvnphan training) runs on the GPU too.
That avoids the CPU data-loader bottleneck on Colab's 2 CPU cores.
"""
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from config import CIFAR10_MEAN, CIFAR10_STD, MOMENTUM, REPO_ROOT, WARMUP_EPOCHS
from sparsity import apply_masks, mask_grads


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_cifar10(device, limit=None):
    """{'train': (x, y), 'test': (x, y)} with x as uint8 [N, 3, 32, 32] on `device`.

    `limit` keeps only the first N images of each split (for quick smoke tests).
    """
    root = os.path.join(REPO_ROOT, "data")
    data = {}
    for split, train in [("train", True), ("test", False)]:
        ds = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
        y = torch.tensor(ds.targets)
        if limit:
            x, y = x[:limit], y[:limit]
        data[split] = (x.to(device), y.to(device))
    return data


def normalize(x):
    """uint8 or [0, 1] float images -> normalized float, as the checkpoints expect."""
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    mean = torch.tensor(CIFAR10_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment(x):
    """Random crop 32 from a 4 px zero-padded image, then random horizontal flip.

    x is uint8 [B, 3, 32, 32]; returns float in [0, 1].
    """
    x = x.float() / 255.0
    b = x.size(0)
    padded = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), device=x.device)
    j = torch.randint(0, 9, (b,), device=x.device)
    ar = torch.arange(32, device=x.device)
    rows = (i[:, None] + ar)[:, :, None]  # [B, 32, 1]
    cols = (j[:, None] + ar)[:, None, :]  # [B, 1, 32]
    batch = torch.arange(b, device=x.device)[:, None, None]
    x = padded[batch, :, rows, cols].permute(0, 3, 1, 2)  # [B, 3, 32, 32]
    flip = torch.rand(b, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)


def _prep(x, channels_last):
    return x.contiguous(memory_format=torch.channels_last) if channels_last else x


@torch.no_grad()
def evaluate(model, data, batch_size=1000, use_amp=False, channels_last=False):
    """Clean test accuracy (%) on data['test']."""
    x_all, y_all = data["test"]
    was_training = model.training
    model.eval()
    correct = 0
    for start in range(0, len(y_all), batch_size):
        x = _prep(normalize(x_all[start:start + batch_size]), channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(x)
        correct += (out.argmax(1) == y_all[start:start + batch_size]).sum().item()
    model.train(was_training)
    return 100.0 * correct / len(y_all)


@torch.no_grad()
def _value(penalty_fn):
    return round(penalty_fn().item(), 2) if penalty_fn is not None else ""


def warmup_cosine(total_steps, warmup_steps):
    """LR multiplier: linear warmup, then cosine decay to 0 (stepped every batch)."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return f


def train(model, data, epochs, lr, weight_decay, batch_size, penalty_fn=None, lam=0.0,
          masks=None, use_amp=False, channels_last=False, log=None, phase="",
          forward_model=None):
    """Train `model` for `epochs` with SGD (Nesterov) and warmup + cosine LR.

    penalty_fn: returns the sparsity penalty (added as lam * penalty) or None.
    masks: if given, pruned entries are kept at exactly zero (grads masked before the step,
           weights re-masked after it).
    log: called with a dict of stats after every epoch.
    forward_model: optional compiled wrapper of `model` used for the forward pass.
    """
    fmodel = forward_model or model
    x_all, y_all = data["train"]
    n = len(y_all)
    steps_per_epoch = math.ceil(n / batch_size)
    total = epochs * steps_per_epoch
    warmup = min(WARMUP_EPOCHS * steps_per_epoch, max(1, total // 10))

    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM, nesterov=True,
                          weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(total, warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    use_penalty = penalty_fn is not None and lam > 0

    for epoch in range(1, epochs + 1):
        model.train()
        start = time.time()
        perm = torch.randperm(n, device=y_all.device)
        loss_sum = torch.zeros((), device=y_all.device)
        correct = torch.zeros((), device=y_all.device)

        for k in range(0, n, batch_size):
            idx = perm[k:k + batch_size]
            x = _prep(normalize(augment(x_all[idx])), channels_last)
            y = y_all[idx]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = fmodel(x)
                ce = F.cross_entropy(out, y)
            loss = ce + lam * penalty_fn() if use_penalty else ce  # penalty in fp32

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if masks:
                mask_grads(model, masks)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if masks:
                apply_masks(model, masks)

            loss_sum += ce.detach() * len(y)
            correct += (out.argmax(1) == y).sum()

        stats = {
            "phase": phase,
            "epoch": epoch,
            "lr": opt.param_groups[0]["lr"],
            "train_loss": loss_sum.item() / n,
            "train_acc": 100.0 * correct.item() / n,
            "test_acc": evaluate(model, data, use_amp=use_amp, channels_last=channels_last),
            "penalty": _value(penalty_fn),
            "seconds": round(time.time() - start, 1),
        }
        print(f"  [{phase}] epoch {epoch}/{epochs}  loss {stats['train_loss']:.4f}  "
              f"train {stats['train_acc']:.2f}%  test {stats['test_acc']:.2f}%  "
              f"({stats['seconds']}s)", flush=True)
        if log:
            log(stats)
    return model
