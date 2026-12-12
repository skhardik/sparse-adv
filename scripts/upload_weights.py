"""Upload one checkpoint to the team's Hugging Face repo.

Examples:
    python scripts/upload_weights.py checkpoints/sparse/resnet18_filter_60.pt
    python scripts/upload_weights.py checkpoints/dense/resnet18_ft.pt --folder dense
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from huggingface_hub import HfApi

from config import DENSE_NAME_RE, REPO_ID, SPARSE_NAME_RE


def upload(path, folder="sparse"):
    """Check the name and contents of one checkpoint, then upload it to {folder}/{filename}."""
    if not os.path.isfile(path):
        sys.exit(f"File not found: {path}")

    filename = os.path.basename(path)
    if folder == "sparse" and not SPARSE_NAME_RE.match(filename):
        sys.exit(f"{filename!r} doesn't follow the naming scheme "
                 "{arch}_{method}_{sparsity}.pt, e.g. resnet18_filter_60.pt")
    if folder == "dense" and not DENSE_NAME_RE.match(filename):
        sys.exit(f"{filename!r} should be {{arch}}.pt or {{arch}}_ft.pt, e.g. resnet18_ft.pt")

    # We only share state_dicts, never pickled models.
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        sys.exit(f"Couldn't load {filename} as a state_dict: {e}")
    if not isinstance(state, dict):
        sys.exit(f"{filename} is a {type(state).__name__}, expected a state_dict. "
                 "Save with torch.save(model.state_dict(), path).")

    path_in_repo = f"{folder}/{filename}"
    HfApi().upload_file(
        path_or_fileobj=path,
        path_in_repo=path_in_repo,
        repo_id=REPO_ID,
        commit_message=f"add {filename}",
    )
    print(f"Uploaded {path} -> {REPO_ID}/{path_in_repo}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file")
    parser.add_argument("--folder", choices=["dense", "sparse"], default="sparse")
    args = parser.parse_args()
    upload(args.file, args.folder)


if __name__ == "__main__":
    main()
