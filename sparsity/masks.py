"""Which layers we prune, how we choose what to prune, and how masks are kept in place.

Decisions (see "Sparsity Considerations.md", section 4b):
- Every conv layer is prunable except the stem (the first conv, which sees the raw image).
  This is the same for all three methods and both architectures. BatchNorm and the final
  linear layer are never counted as prunable.
- We mask (set to exactly 0) and never delete, so tensor shapes never change. That is why
  ResNet's residual additions don't restrict which convs we can prune.
- The same fraction is pruned in every prunable layer, picked by magnitude:
    l1      : individual weights with the smallest |w|
    filter  : output filters W[o, :, :, :] with the smallest L2 norm
    channel : input channels W[:, i, :, :] with the smallest L2 norm
  Each method only looks at one layer's own weight tensor (no coordination across layers).
  On DenseNet, `filter` therefore removes a feature for every later layer that would see it,
  while `channel` only cuts one layer's connection to an earlier feature.
- For `filter`, the BatchNorm entries that normalize a pruned output channel get gamma and
  beta zeroed too. Otherwise BN turns the all-zero channel into a constant beta and the
  "pruned" feature still sends a signal forward. `channel` pruning needs no BN change.

Masks are dicts {parameter name: 0/1 tensor}. Pruned weights are exactly zero, so a conv
mask can always be rebuilt from a checkpoint with (weight != 0); no mask files are saved.
"""
import torch
import torch.nn as nn

from config import STEM


def prunable_convs(model, arch):
    """(name, conv) for every prunable conv layer: all Conv2d layers except the stem.

    This one list is used by penalties.py, masks.py and measure.py so they always agree.
    """
    return [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, nn.Conv2d) and name != STEM[arch]
    ]


def _resnet_bn_targets(model):
    """ResNet-18: each conv is followed directly by its own BN."""
    targets = {}
    for name, m in model.named_modules():
        if hasattr(m, "conv1") and hasattr(m, "bn2"):  # a BasicBlock
            targets[f"{name}.conv1"] = [(f"{name}.bn1", 0)]
            targets[f"{name}.conv2"] = [(f"{name}.bn2", 0)]
            if m.downsample is not None:
                targets[f"{name}.downsample.0"] = [(f"{name}.downsample.1", 0)]
    return targets


def _densenet_bn_targets(model):
    """DenseNet-121: where each conv's output channels get normalized.

    - A dense layer's conv1 feeds only its own norm2.
    - A dense layer's conv2 output is concatenated onto the block's features, so it is
      normalized (at a channel offset) by every later layer's norm1 in the block and by the
      BN after the block (the next transition's norm, or norm5 after the last block).
    - A transition conv's output is the next block's input, so it is normalized (offset 0)
      by every layer's norm1 in that block and by the BN after that block.
    """
    feats = model.features
    blocks = [n for n in feats._modules if n.startswith("denseblock")]
    targets = {}
    for b, bname in enumerate(blocks, start=1):
        layers = [n for n in feats._modules[bname]._modules]
        first = feats._modules[bname]._modules[layers[0]]
        c_in = first.norm1.num_features
        growth = first.conv2.out_channels
        after = f"features.transition{b}.norm" if f"transition{b}" in feats._modules else "features.norm5"

        for j, lname in enumerate(layers):
            prefix = f"features.{bname}.{lname}"
            targets[f"{prefix}.conv1"] = [(f"{prefix}.norm2", 0)]
            offset = c_in + j * growth
            later = [(f"features.{bname}.{l}.norm1", offset) for l in layers[j + 1:]]
            targets[f"{prefix}.conv2"] = later + [(after, offset)]

        if b > 1:
            block_bns = [(f"features.{bname}.{l}.norm1", 0) for l in layers]
            targets[f"features.transition{b - 1}.conv"] = block_bns + [(after, 0)]
    return targets


def filter_bn_targets(model, arch):
    """{conv name: [(bn name, channel offset), ...]} for every prunable conv.

    Output channel o of the conv is normalized by entry (offset + o) of each listed BN.
    """
    if arch == "resnet18":
        targets = _resnet_bn_targets(model)
    elif arch == "densenet121":
        targets = _densenet_bn_targets(model)
    else:
        raise ValueError(f"unknown arch {arch!r}")
    missing = [n for n, _ in prunable_convs(model, arch) if n not in targets]
    if missing:
        raise RuntimeError(f"no BN mapping for prunable convs: {missing}")
    return targets


def _smallest(scores, frac):
    """Indices of the round(frac * len) smallest scores."""
    k = round(frac * scores.numel())
    return scores.argsort()[:k]


def build_masks(model, arch, method, sparsity):
    """Masks that zero `sparsity` percent of every prunable conv layer, by magnitude.

    sparsity is a percentage (20, 40, ...). For `filter`, also masks the matching BN
    gamma/beta entries. Counts are rounded per layer, so the measured sparsity can be a
    little off the target for layers with few filters/channels; measure.py reports it.
    """
    if method not in ("l1", "filter", "channel"):
        raise ValueError(f"unknown method {method!r}")
    frac = sparsity / 100.0
    modules = dict(model.named_modules())
    bn_targets = filter_bn_targets(model, arch) if method == "filter" else {}
    masks = {}

    for name, conv in prunable_convs(model, arch):
        W = conv.weight.detach().float()
        # Contiguous even if the model is channels_last, so view(-1) and the
        # flatten() indices above use the same (logical) element order.
        mask = torch.ones_like(conv.weight, memory_format=torch.contiguous_format)

        if method == "l1":
            pruned = _smallest(W.abs().flatten(), frac)
            mask.view(-1)[pruned] = 0
        elif method == "filter":
            pruned = _smallest(W.flatten(1).norm(dim=1), frac)
            mask[pruned] = 0
            for bn_name, offset in bn_targets[name]:
                bn = modules[bn_name]
                for pname in ("weight", "bias"):
                    key = f"{bn_name}.{pname}"
                    if key not in masks:
                        masks[key] = torch.ones_like(getattr(bn, pname))
                    masks[key][offset + pruned] = 0
        else:  # channel
            pruned = _smallest(W.transpose(0, 1).flatten(1).norm(dim=1), frac)
            mask[:, pruned] = 0

        masks[f"{name}.weight"] = mask
    return masks


@torch.no_grad()
def apply_masks(model, masks):
    """Zero every masked parameter. Call after each optimizer step."""
    params = dict(model.named_parameters())
    for key, mask in masks.items():
        params[key].mul_(mask)


@torch.no_grad()
def mask_grads(model, masks):
    """Zero gradients of pruned entries before the optimizer step, so momentum never
    builds up on them (belt and braces next to apply_masks)."""
    params = dict(model.named_parameters())
    for key, mask in masks.items():
        if params[key].grad is not None:
            params[key].grad.mul_(mask)
