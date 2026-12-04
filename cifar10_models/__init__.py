# Model definitions in this folder are copied unchanged from
# https://github.com/huyvnphan/PyTorch_CIFAR10 (MIT, see LICENSE in this folder).
# Only this __init__.py is ours.

import os
import sys

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError

# Allow importing config.py from the repo root regardless of working directory
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from .densenet import densenet121 as _densenet121
from .resnet import resnet18 as _resnet18

_CHECKPOINT_DIR = os.path.join(_REPO_ROOT, "checkpoints")

_ARCH_BUILDERS = {
    "densenet121": _densenet121,
    "resnet18": _resnet18,
}


def _download_ckpt(path_in_repo: str, local_dir: str = _CHECKPOINT_DIR) -> str:
    """Download a checkpoint from HF into checkpoints/ (cached locally after first run)."""
    local_path = os.path.join(local_dir, path_in_repo)
    if os.path.isfile(local_path):
        return local_path
    try:
        return hf_hub_download(
            repo_id=REPO_ID,
            filename=path_in_repo,
            local_dir=local_dir,
        )
    except RepositoryNotFoundError as exc:
        raise RuntimeError(
            f"Cannot access {REPO_ID}. It is private: run `hf auth login` "
            "with an account in the ece661sparseattack organization."
        ) from exc


def _load_dense(arch: str, pretrained: bool = False, progress: bool = True, device: str = "cpu", **kwargs):
    # Always build with pretrained=False so upstream code doesn't look for cifar10_models/state_dicts/
    model = _ARCH_BUILDERS[arch](pretrained=False, progress=progress, device=device, **kwargs)
    if pretrained:
        ckpt_path = _download_ckpt(f"dense/{arch}.pt")
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    return model


def densenet121(pretrained: bool = False, progress: bool = True, device: str = "cpu", **kwargs):
    """CIFAR-10 DenseNet-121; downloads dense/densenet121.pt from HF when pretrained=True."""
    return _load_dense("densenet121", pretrained=pretrained, progress=progress, device=device, **kwargs)


def resnet18(pretrained: bool = False, progress: bool = True, device: str = "cpu", **kwargs):
    """CIFAR-10 ResNet-18; downloads dense/resnet18.pt from HF when pretrained=True."""
    return _load_dense("resnet18", pretrained=pretrained, progress=progress, device=device, **kwargs)


def load_sparse_model(filename: str, device: str = "cpu", **kwargs):
    """Load a sparse checkpoint (e.g., 'resnet18_filter_60.pt') from HF sparse/ folder."""
    arch = filename.split("_", 1)[0]
    if arch not in _ARCH_BUILDERS:
        raise ValueError(f"Unsupported architecture '{arch}' inferred from {filename!r}.")
    model = _ARCH_BUILDERS[arch](pretrained=False, device=device, **kwargs)
    ckpt_path = _download_ckpt(f"sparse/{filename}")
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    return model


__all__ = ["densenet121", "resnet18", "load_sparse_model"]
