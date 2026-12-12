"""Train sparse models: one penalty phase, then prune + masked fine-tune for each level.

The penalty phase doesn't depend on the target sparsity, so it runs once per (arch, method)
and every sparsity level branches from the same penalty checkpoint (Sparsity Considerations
Q8). Finished models go to checkpoints/sparse/{arch}_{method}_{sparsity}.pt.

Re-running the same command resumes: a saved penalty checkpoint is reused and finished
sparsity levels are skipped (use --overwrite to retrain).

Examples:
    python scripts/train_sparse.py --arch resnet18 --method filter --lam auto --upload
    python scripts/train_sparse.py --arch resnet18 --method l1 --lam 1e-4 --sparsity 80 40
    python scripts/train_sparse.py --arch resnet18 --method dense --upload   # dense fine-tuned control
    python scripts/train_sparse.py --arch resnet18 --method l1 --lam 1e-4 --limit 256 \\
        --epochs-penalty 1 --epochs-finetune 1 --sparsity 80          # quick smoke test
"""
import argparse
import copy
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import config
from cifar10_models import _download_ckpt
from sparsity import apply_masks, build_masks, prunable_convs, report, sparsity_penalty
from training import evaluate, get_device, load_cifar10, seed_everything, train


def append_csv(path, row):
    """Append one dict as a CSV row, writing the header if the file is new."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def save_state_dict(model, path):
    """Save model.state_dict() only (on CPU, standard memory layout)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save(state, path)


def load_dense(arch, out_dir):
    """The pretrained dense model, downloaded from the Hub into out_dir/dense/ if needed."""
    path = _download_ckpt(f"dense/{arch}.pt", local_dir=out_dir)
    return config.load_model(path, arch)


def resolve_lambda(lam, arch, method, lambda_dir):
    """A float, or 'auto' to read the value chosen by lambda_sweep.py."""
    if method == "dense":
        return 0.0
    if lam != "auto":
        return float(lam)
    path = os.path.join(lambda_dir, f"{arch}_{method}.json")
    if not os.path.exists(path):
        sys.exit(f"--lam auto but {path} doesn't exist. Run scripts/lambda_sweep.py first "
                 "or pass a number.")
    with open(path) as f:
        chosen = json.load(f)["lam"]
    print(f"Using lambda = {chosen:g} from {path}")
    return chosen


@torch.no_grad()
def masked_nonzeros(model, masks):
    """Number of entries that are masked out but not exactly zero (should be 0)."""
    params = dict(model.named_parameters())
    return sum(int((params[k][mask == 0] != 0).sum()) for k, mask in masks.items())


def check_saved(path, model, arch):
    """Reload a saved checkpoint and confirm its sparsity matches the in-memory model."""
    reloaded = config.build_model(arch)
    reloaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    saved = report(reloaded, arch)
    live = report(copy.deepcopy(model).cpu().float(), arch)
    if abs(saved["prunable"] - live["prunable"]) > 1e-6:
        raise RuntimeError(f"sparsity changed on save/load for {path}: {saved} vs {live}")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arch", choices=config.ARCHS, required=True)
    parser.add_argument("--method", choices=config.METHODS + ["dense"], required=True,
                        help="'dense' trains the dense fine-tuned control (lambda 0, no pruning)")
    parser.add_argument("--sparsity", type=int, nargs="+", default=config.SPARSITIES,
                        choices=config.SPARSITIES, help="levels to train, in this order")
    parser.add_argument("--lam", default="auto", help="penalty strength, or 'auto' (from lambda_sweep.py)")
    parser.add_argument("--epochs-penalty", type=int, default=config.EPOCHS_PENALTY)
    parser.add_argument("--epochs-finetune", type=int, default=config.EPOCHS_FINETUNE)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(config.REPO_ROOT, "checkpoints"))
    parser.add_argument("--log-dir", default=os.path.join(config.REPO_ROOT, "results", "train_logs"))
    parser.add_argument("--lambda-dir", default=os.path.join(config.REPO_ROOT, "results", "lambda"))
    parser.add_argument("--upload", action="store_true", help="upload each finished model to the Hub")
    parser.add_argument("--overwrite", action="store_true", help="retrain even if checkpoints exist")
    parser.add_argument("--limit", type=int, default=None, help="use only N images per split (smoke test)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--compile", action="store_true", help="torch.compile the forward pass")
    args = parser.parse_args()

    if args.upload:
        from scripts.upload_weights import upload

    seed_everything(args.seed)
    device = get_device(args.device)
    use_amp = device.type == "cuda"
    channels_last = device.type == "cuda"
    arch, method = args.arch, args.method
    lam = resolve_lambda(args.lam, arch, method, args.lambda_dir)
    print(f"{arch} / {method} / lambda {lam:g} on {device} (amp={use_amp})")

    data = load_cifar10(device, limit=args.limit)
    hp = dict(lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
              use_amp=use_amp, channels_last=channels_last)

    def prepare(model):
        model = model.to(device)
        if channels_last:
            model = model.to(memory_format=torch.channels_last)
        fmodel = torch.compile(model) if args.compile else None
        return model, fmodel

    model, fmodel = prepare(load_dense(arch, args.out))
    acc_dense = evaluate(model, data, use_amp=use_amp, channels_last=channels_last)
    print(f"Dense pretrained accuracy: {acc_dense:.2f}%")

    # ---- Phase 1: penalty fine-tune (once per arch/method) ----
    tag = "dense" if method == "dense" else f"{method}_lam{lam:g}"
    penalty_path = os.path.join(args.out, "penalty", f"{arch}_{tag}.pt")
    penalty_fn = None if method == "dense" else (lambda: sparsity_penalty(model, arch, method))

    if os.path.exists(penalty_path) and not args.overwrite:
        print(f"Reusing penalty checkpoint {penalty_path}")
        model.load_state_dict(torch.load(penalty_path, map_location=device, weights_only=True))
    else:
        print(f"Phase 1: {args.epochs_penalty} epochs with the {method} penalty")
        log_path = os.path.join(args.log_dir, f"{arch}_{tag}_penalty.csv")
        if os.path.exists(log_path):
            os.remove(log_path)
        train(model, data, args.epochs_penalty, penalty_fn=penalty_fn, lam=lam,
              log=lambda r: append_csv(log_path, r), phase="penalty", forward_model=fmodel, **hp)
        save_state_dict(model, penalty_path)
    acc_penalty = evaluate(model, data, use_amp=use_amp, channels_last=channels_last)
    print(f"Accuracy after penalty phase: {acc_penalty:.2f}%")

    # ---- Dense control: second phase without pruning, same schedule ----
    if method == "dense":
        final_path = os.path.join(args.out, "dense", config.control_name(arch))
        if os.path.exists(final_path) and not args.overwrite:
            print(f"{final_path} already exists, skipping")
        else:
            print(f"Phase 2: {args.epochs_finetune} epochs fine-tuning, no pruning (control)")
            log_path = os.path.join(args.log_dir, f"{arch}_dense_ft.csv")
            if os.path.exists(log_path):
                os.remove(log_path)
            start = time.time()
            train(model, data, args.epochs_finetune, log=lambda r: append_csv(log_path, r),
                  phase="finetune", forward_model=fmodel, **hp)
            save_state_dict(model, final_path)
            stats = check_saved(final_path, model, arch)
            acc = evaluate(model, data, use_amp=use_amp, channels_last=channels_last)
            append_csv(os.path.join(args.log_dir, "summary.csv"), {
                "arch": arch, "method": "dense_ft", "sparsity": 0, "lam": 0,
                "acc_dense": acc_dense, "acc_after_penalty": acc_penalty, "acc_after_prune": "",
                "acc_final": acc, "prunable_sparsity": stats["prunable"],
                "all_conv_sparsity": stats["all_conv"], "flops_removed": stats["flops_removed"],
                "minutes": round((time.time() - start) / 60, 1),
            })
            print(f"Saved {final_path}: accuracy {acc:.2f}%")
        if args.upload:
            upload(final_path, "dense")
        return

    # ---- Phase 2 + 3 for each level: prune, then masked fine-tune ----
    penalized_state = copy.deepcopy(model.state_dict())
    for s in args.sparsity:
        final_path = os.path.join(args.out, "sparse", config.sparse_name(arch, method, s))
        if os.path.exists(final_path) and not args.overwrite:
            print(f"{final_path} already exists, skipping")
        else:
            print(f"\n=== {arch} {method} {s}% ===")
            start = time.time()
            model.load_state_dict(penalized_state)
            masks = build_masks(model, arch, method, s)
            apply_masks(model, masks)
            pruned = report(model, arch)
            conv_masks = [masks[f"{n}.weight"] for n, _ in prunable_convs(model, arch)]
            target = 100.0 * sum(int((mk == 0).sum()) for mk in conv_masks) / sum(mk.numel() for mk in conv_masks)
            print(f"Mask covers {target:.2f}% of prunable conv weights; "
                  f"{pruned['prunable'] - target:.2f} points more were already exactly zero")
            acc_pruned = evaluate(model, data, use_amp=use_amp, channels_last=channels_last)
            print(f"Pruned to {pruned['prunable']:.2f}% of prunable conv weights "
                  f"({pruned['all_conv']:.2f}% of all conv weights); accuracy {acc_pruned:.2f}%")

            log_path = os.path.join(args.log_dir, f"{arch}_{method}_{s}.csv")
            if os.path.exists(log_path):
                os.remove(log_path)
            train(model, data, args.epochs_finetune, masks=masks,
                  log=lambda r: append_csv(log_path, r), phase=f"finetune {s}%",
                  forward_model=fmodel, **hp)

            # Every masked entry must still be exactly zero. (The total zero count can move a
            # little: unmasked weights that only see pruned inputs decay to ~1e-45 and flip
            # between that and 0 in float32. Those are real zeros, not a masking bug.)
            leaked = masked_nonzeros(model, masks)
            if leaked:
                raise RuntimeError(f"{leaked} masked weights became non-zero during fine-tuning")
            save_state_dict(model, final_path)
            stats = check_saved(final_path, model, arch)
            acc = evaluate(model, data, use_amp=use_amp, channels_last=channels_last)
            append_csv(os.path.join(args.log_dir, "summary.csv"), {
                "arch": arch, "method": method, "sparsity": s, "lam": lam,
                "acc_dense": acc_dense, "acc_after_penalty": acc_penalty,
                "acc_after_prune": acc_pruned, "acc_final": acc,
                "prunable_sparsity": stats["prunable"], "all_conv_sparsity": stats["all_conv"],
                "flops_removed": stats["flops_removed"],
                "minutes": round((time.time() - start) / 60, 1),
            })
            print(f"Saved {final_path}: accuracy {acc:.2f}%, "
                  f"{stats['prunable']:.2f}% sparse, {stats['flops_removed']:.1f}% FLOPs removed")
        if args.upload:
            upload(final_path, "sparse")


if __name__ == "__main__":
    main()
