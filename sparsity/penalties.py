"""Sparsity-inducing penalties added to the loss during the penalty phase.

All three are summed over the prunable conv layers (masks.prunable_convs):

    l1      : sum_w |w|
    filter  : sum_o sqrt(n_o) * ||W[o, :, :, :]||_2     (group lasso over output filters)
    channel : sum_i sqrt(n_i) * ||W[:, i, :, :]||_2     (group lasso over input channels)

where n is the number of weights in the group. Scaling each group by sqrt(group size)
(Yuan & Lin 2006) makes the pull on every individual weight about lambda in size, for every
method, layer and architecture: the gradient of sqrt(n) * ||W_g|| with respect to one weight
is sqrt(n) * w / ||W_g||, and ||W_g|| is about sqrt(n) times a typical |w|. That is the same
per-weight pull as l1 (gradient sign(w)), so one lambda means the same thing everywhere.
We sum rather than average so the per-weight pull doesn't shrink as the model gets bigger.
"""
import torch

from .masks import prunable_convs

_EPS = 1e-12  # keeps the norm's gradient finite if a group is exactly zero


def _group_norms(W, dim):
    """L2 norm of each group, where `dim` is the axis that indexes the groups."""
    other = [d for d in range(W.dim()) if d != dim]
    return torch.sqrt((W * W).sum(dim=other) + _EPS)


def sparsity_penalty(model, arch, method):
    """The penalty for `method` ('l1', 'filter' or 'channel') as a scalar tensor (fp32)."""
    total = 0.0
    for _, conv in prunable_convs(model, arch):
        W = conv.weight.float()
        if method == "l1":
            total = total + W.abs().sum()
        elif method == "filter":
            group_size = W[0].numel()  # in * k * k
            total = total + group_size ** 0.5 * _group_norms(W, 0).sum()
        elif method == "channel":
            group_size = W[:, 0].numel()  # out * k * k
            total = total + group_size ** 0.5 * _group_norms(W, 1).sum()
        else:
            raise ValueError(f"unknown method {method!r}")
    return total
