"""Measure how sparse a model is.

Sparsity is reported over conv weights only (not BatchNorm, not the final linear layer):
- prunable : zeros / weights over the prunable convs (every conv except the stem).
  This is the number the 20/40/60/80 labels refer to.
- all_conv : zeros / weights over every conv, stem included.
- flops_removed : share of conv multiply-adds that hit a zero weight, assuming zeros could be
  skipped. Lets us compare methods at matched FLOPs later without retraining.
"""
import torch
import torch.nn as nn

from .masks import prunable_convs


@torch.no_grad()
def conv_sparsity(model, arch):
    """{'prunable': %, 'all_conv': %} of conv weights that are exactly zero."""
    prunable = {id(m) for _, m in prunable_convs(model, arch)}
    zeros = {"prunable": 0, "all_conv": 0}
    total = {"prunable": 0, "all_conv": 0}
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            z = (m.weight == 0).sum().item()
            n = m.weight.numel()
            zeros["all_conv"] += z
            total["all_conv"] += n
            if id(m) in prunable:
                zeros["prunable"] += z
                total["prunable"] += n
    return {k: 100.0 * zeros[k] / total[k] for k in zeros}


@torch.no_grad()
def flops_removed(model):
    """% of conv multiply-adds that use a zero weight, for one 32x32 image."""
    out_sizes = {}

    def hook(module, inputs, output):
        out_sizes[module] = output.shape[-2] * output.shape[-1]

    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    handles = [m.register_forward_hook(hook) for m in convs]
    was_training = model.training
    model.eval()
    p = next(model.parameters())
    model(torch.zeros(1, 3, 32, 32, device=p.device, dtype=p.dtype))
    model.train(was_training)
    for h in handles:
        h.remove()

    dense = sum(m.weight.numel() * out_sizes[m] for m in convs)
    kept = sum((m.weight != 0).sum().item() * out_sizes[m] for m in convs)
    return 100.0 * (1 - kept / dense)


def report(model, arch):
    """All sparsity numbers in one dict."""
    out = conv_sparsity(model, arch)
    out["flops_removed"] = flops_removed(model)
    return out
