"""Evaluate clean CIFAR-10 accuracy, loss, confidence, latency, and sparsity across models.

Examples:
    python scripts/evaluate_models.py                         # evaluate all local + HF models
    python scripts/evaluate_models.py --local-only            # only evaluate checkpoints/ on disk
    python scripts/evaluate_models.py --arch resnet18         # filter by architecture
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from huggingface_hub import list_repo_files
from huggingface_hub.errors import RepositoryNotFoundError
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cifar10_models import _download_ckpt, densenet121, load_sparse_model, resnet18
from config import (
    ARCHS,
    CIFAR10_MEAN,
    CIFAR10_STD,
    DENSE_NAME_RE,
    REPO_ID,
    SPARSE_NAME_RE,
)


def get_cifar10_test_loader(data_dir: str = "./data", batch_size: int = 256) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
    return DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)


def compute_sparsity_stats(model: nn.Module) -> dict:
    """Measure global parameter sparsity, conv sparsity, and structured filter/channel zeros."""
    total_params = 0
    zero_params = 0
    conv_total = 0
    conv_zeros = 0
    total_filters = 0
    zero_filters = 0
    total_channels = 0
    zero_channels = 0

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            w = module.weight.detach()
            total_params += w.numel()
            zero_params += (w == 0).sum().item()

        if isinstance(module, nn.Conv2d):
            w = module.weight.detach()  # (C_out, C_in, kH, kW)
            conv_total += w.numel()
            conv_zeros += (w == 0).sum().item()

            # Output filters (dim 0)
            filter_norms = w.view(w.size(0), -1).abs().sum(dim=1)
            total_filters += filter_norms.numel()
            zero_filters += (filter_norms == 0).sum().item()

            # Input channels (dim 1)
            channel_norms = w.permute(1, 0, 2, 3).contiguous().view(w.size(1), -1).abs().sum(dim=1)
            total_channels += channel_norms.numel()
            zero_channels += (channel_norms == 0).sum().item()

    return {
        "global_sparsity_pct": 100.0 * zero_params / max(total_params, 1),
        "conv_sparsity_pct": 100.0 * conv_zeros / max(conv_total, 1),
        "zero_filters_pct": 100.0 * zero_filters / max(total_filters, 1),
        "zero_channels_pct": 100.0 * zero_channels / max(total_channels, 1),
        "nonzero_params": total_params - zero_params,
        "total_params": total_params,
    }


@torch.no_grad()
def evaluate_clean(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Compute Top-1 accuracy, Top-5 accuracy, cross-entropy loss, confidence, and latency."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_samples = 0
    total_loss = 0.0
    top1_correct = 0
    top5_correct = 0
    conf_sum = 0.0

    # Warmup pass for accurate timing
    dummy = torch.randn(1, 3, 32, 32, device=device)
    _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)
        probs = torch.softmax(logits, dim=1)
        max_conf, _ = probs.max(dim=1)

        _, top5_pred = logits.topk(5, dim=1, largest=True, sorted=True)
        correct = top5_pred.eq(targets.view(-1, 1).expand_as(top5_pred))

        batch_size = targets.size(0)
        total_samples += batch_size
        total_loss += loss.item()
        top1_correct += correct[:, 0].sum().item()
        top5_correct += correct.any(dim=1).sum().item()
        conf_sum += max_conf.sum().item()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "top1_acc": 100.0 * top1_correct / total_samples,
        "top5_acc": 100.0 * top5_correct / total_samples,
        "avg_loss": total_loss / total_samples,
        "mean_conf": 100.0 * conf_sum / total_samples,
        "ms_per_image": elapsed_ms / total_samples,
    }


def discover_checkpoints(ckpt_dir: str, local_only: bool, arch_filter: str | None):
    """Collect (kind, filename) tuples from local checkpoints/ and optionally HF repo."""
    found = set()

    for kind, regex in [("dense", DENSE_NAME_RE), ("sparse", SPARSE_NAME_RE)]:
        sub = os.path.join(ckpt_dir, kind)
        if os.path.isdir(sub):
            for fname in os.listdir(sub):
                if regex.match(fname):
                    found.add((kind, fname))

    if not local_only:
        try:
            for repo_path in list_repo_files(REPO_ID):
                parts = repo_path.split("/")
                if len(parts) != 2:
                    continue
                kind, fname = parts
                if kind == "dense" and DENSE_NAME_RE.match(fname):
                    found.add((kind, fname))
                elif kind == "sparse" and SPARSE_NAME_RE.match(fname):
                    found.add((kind, fname))
        except RepositoryNotFoundError:
            print(f"[warn] Could not list {REPO_ID}; falling back to local checkpoints only.")

    items = sorted(found, key=lambda x: (0 if x[0] == "dense" else 1, x[1]))
    if arch_filter:
        items = [item for item in items if item[1].startswith(arch_filter)]
    return items


def parse_metadata(kind: str, fname: str) -> dict:
    stem = fname[:-3]  # strip .pt
    if kind == "dense":
        if stem.endswith("_ft"):  # dense fine-tuned control, e.g. resnet18_ft.pt
            return {"arch": stem[:-3], "method": "dense_ft", "target_sparsity": 0}
        return {"arch": stem, "method": "dense", "target_sparsity": 0}
    arch, method, sparsity = stem.split("_")
    return {"arch": arch, "method": method, "target_sparsity": int(sparsity)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--arch", choices=ARCHS, default=None)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--min-acc", type=float, default=75.0,
                        help="Flag sparse models whose Top-1 accuracy drops below this threshold.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running clean evaluation on device: {device}")

    items = discover_checkpoints(args.ckpt_dir, args.local_only, args.arch)
    if not items:
        sys.exit("No matching dense or sparse checkpoints found locally or on Hugging Face.")

    loader = get_cifar10_test_loader(data_dir=args.data_dir, batch_size=args.batch_size)
    dense_builders = {"resnet18": resnet18, "densenet121": densenet121}

    rows = []
    for kind, fname in items:
        meta = parse_metadata(kind, fname)
        if kind == "dense" and meta["method"] == "dense_ft":
            model = dense_builders[meta["arch"]](pretrained=False, device=str(device))
            path = _download_ckpt(f"dense/{fname}", local_dir=args.ckpt_dir)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        elif kind == "dense":
            model = dense_builders[meta["arch"]](pretrained=True, device=str(device))
        else:
            model = dense_builders[meta["arch"]](pretrained=False, device=str(device))
            path = _download_ckpt(f"sparse/{fname}", local_dir=args.ckpt_dir)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))

        # The builders' device= only sets map_location for loading; move the model explicitly.
        model = model.to(device)
        sparsity_stats = compute_sparsity_stats(model)
        eval_stats = evaluate_clean(model, loader, device)

        valid = eval_stats["top1_acc"] >= args.min_acc
        row = {
            "checkpoint": f"{kind}/{fname}",
            **meta,
            **eval_stats,
            **sparsity_stats,
            "valid": "PASS" if valid else "LOW_ACC",
        }
        rows.append(row)
        print(
            f"[{row['valid']}] {row['checkpoint']:<32} | "
            f"Top-1: {row['top1_acc']:6.2f}% | Top-5: {row['top5_acc']:6.2f}% | "
            f"Loss: {row['avg_loss']:.4f} | "
            f"Conv Zero: {row['conv_sparsity_pct']:5.1f}% "
            f"(Filters: {row['zero_filters_pct']:4.1f}%, Channels: {row['zero_channels_pct']:4.1f}%)"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "clean_eval.csv")
    fieldnames = [
        "checkpoint", "arch", "method", "target_sparsity",
        "top1_acc", "top5_acc", "avg_loss", "mean_conf", "ms_per_image",
        "global_sparsity_pct", "conv_sparsity_pct", "zero_filters_pct", "zero_channels_pct",
        "nonzero_params", "total_params", "valid",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved evaluation report to {csv_path}")


if __name__ == "__main__":
    main()