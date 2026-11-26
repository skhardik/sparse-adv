"""Download checkpoints from the team's Hugging Face repo into checkpoints/.

Examples:
    python scripts/download_weights.py                      # dense models
    python scripts/download_weights.py --folder sparse --match resnet18
    python scripts/download_weights.py --folder all
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import hf_hub_download, list_repo_files
from huggingface_hub.errors import RepositoryNotFoundError

from config import REPO_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", choices=["dense", "sparse", "all"], default="dense")
    parser.add_argument("--match", default="", help="only files whose name contains this, e.g. resnet18")
    parser.add_argument("--out", default="checkpoints")
    args = parser.parse_args()

    try:
        files = list_repo_files(REPO_ID)
    except RepositoryNotFoundError:
        sys.exit(f"Can't access {REPO_ID}. It's private: run `hf auth login` "
                 "with an account in the ece661sparseattack org.")

    files = [f for f in files if f.endswith(".pt")]
    if args.folder != "all":
        files = [f for f in files if f.startswith(args.folder + "/")]
    if args.match:
        files = [f for f in files if args.match in os.path.basename(f)]

    if not files:
        print(f"No .pt files in {REPO_ID} match --folder {args.folder} --match '{args.match}'.")
        return

    for f in files:
        # local_dir keeps the dense/ and sparse/ subfolders from the repo
        path = hf_hub_download(REPO_ID, f, local_dir=args.out)
        print(path)


if __name__ == "__main__":
    main()
