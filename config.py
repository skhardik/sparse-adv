"""Shared constants and model helpers for the project."""
import os
import re

import torch

from cifar10_models import densenet121, resnet18

# Top of config.py
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # Automatically populates HF_TOKEN, OPENAI_API_KEY, and OPENAI_BASE_URL
DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"

# Private Hugging Face model repo that holds all checkpoints.
REPO_ID = "ece661sparseattack/modelss"

ARCHS = ["resnet18", "densenet121"]
METHODS = ["l1", "filter", "channel"]
SPARSITIES = [20, 40, 60, 80]

# Normalization the huyvnphan checkpoints were trained with.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)

# dense/{arch}.pt and sparse/{arch}_{method}_{sparsity}.pt
DENSE_NAME_RE = re.compile(r"^(%s)\.pt$" % "|".join(ARCHS))
SPARSE_NAME_RE = re.compile(
    r"^(%s)_(%s)_(%s)\.pt$"
    % ("|".join(ARCHS), "|".join(METHODS), "|".join(str(s) for s in SPARSITIES))
)

_BUILDERS = {"resnet18": resnet18, "densenet121": densenet121}


def sparse_name(arch, method, sparsity):
    """Checkpoint filename for a sparse model, e.g. resnet18_filter_60.pt."""
    return f"{arch}_{method}_{sparsity}.pt"


def build_model(arch):
    """Untrained CIFAR-10 model for `arch` ('resnet18' or 'densenet121')."""
    if arch not in _BUILDERS:
        raise ValueError(f"unknown arch {arch!r}, expected one of {ARCHS}")
    return _BUILDERS[arch]()


def arch_from_path(path):
    """Read the arch from a checkpoint filename like densenet121_l1_80.pt."""
    name = os.path.basename(path)
    for arch in ARCHS:
        if name == f"{arch}.pt" or name.startswith(f"{arch}_"):
            return arch
    raise ValueError(f"can't tell the arch from filename {name!r}")


def load_model(path, arch=None):
    """Build the model and load a state_dict checkpoint (on CPU) into it."""
    arch = arch or arch_from_path(path)
    model = build_model(arch)
    state_dict = torch.load(path, map_location="cpu")
    model.load_state_dict(state_dict)
    return model

def get_gemini_client() -> OpenAI:
    """Return an OpenAI client configured via OPENAI_API_KEY and OPENAI_BASE_URL in .env."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your course key."
        )
    return OpenAI()
