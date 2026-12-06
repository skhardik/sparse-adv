"""Pick lambda for each (arch, method) with a short penalty-phase run (Sparsity Considerations Q7).

For each lambda, start from the dense model, train a few epochs with the penalty, and record
clean test accuracy. Also record accuracy right after a one-shot cut at --prune-at percent
(no fine-tuning), which shows whether the penalty is actually preparing the model for pruning.

Rule: pick the largest lambda whose accuracy stays within --tolerance points of the
lambda = 0 run (same schedule, no penalty), so the comparison isolates the penalty itself.
The choice is saved to results/lambda/{arch}_{method}.json, where
`train_sparse.py --lam auto` reads it.

Example:
    python scripts/lambda_sweep.py --arch resnet18
    python scripts/lambda_sweep.py --arch resnet18 --method filter --lams 0 1e-5 1e-4 1e-3
"""
import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import config
from scripts.train_sparse import append_csv, load_dense
from sparsity import apply_masks, build_masks, sparsity_penalty
from training import evaluate, get_device, load_cifar10, seed_everything, train


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arch", choices=config.ARCHS, required=True)
    parser.add_argument("--method", nargs="+", choices=config.METHODS, default=config.METHODS)
    parser.add_argument("--lams", type=float, nargs="+", default=[0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="max accuracy drop (points) vs the lambda = 0 run")
    parser.add_argument("--prune-at", type=int, default=80)
    parser.add_argument("--lr", type=float, default=config.LR)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(config.REPO_ROOT, "checkpoints"))
    parser.add_argument("--lambda-dir", default=os.path.join(config.REPO_ROOT, "results", "lambda"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = get_device(args.device)
    use_amp = channels_last = device.type == "cuda"
    data = load_cifar10(device, limit=args.limit)
    hp = dict(lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
              use_amp=use_amp, channels_last=channels_last)
    ev = dict(use_amp=use_amp, channels_last=channels_last)

    def fresh_model():
        model = load_dense(args.arch, args.out).to(device)
        return model.to(memory_format=torch.channels_last) if channels_last else model

    def pruned_acc(model, method):
        m = copy.deepcopy(model)
        apply_masks(m, build_masks(m, args.arch, method, args.prune_at))
        return evaluate(m, data, **ev)

    # The lambda = 0 run is the same for every method, so train it once.
    lams = sorted(set(args.lams))
    ref_model = None
    if 0 in lams:
        print(f"\n--- lambda = 0 (reference), {args.epochs} epochs ---")
        seed_everything(args.seed)
        ref_model = fresh_model()
        train(ref_model, data, args.epochs, phase="lam 0", **hp)
        ref_acc = evaluate(ref_model, data, **ev)
    else:
        ref_acc = evaluate(fresh_model(), data, **ev)
        print(f"No lambda = 0 in --lams; comparing against the dense model ({ref_acc:.2f}%)")

    for method in args.method:
        rows = []
        if ref_model is not None:
            rows.append({"lam": 0.0, "acc": ref_acc, "acc_pruned": pruned_acc(ref_model, method)})
        for lam in [l for l in lams if l > 0]:
            print(f"\n--- {args.arch} {method} lambda = {lam:g}, {args.epochs} epochs ---")
            seed_everything(args.seed)
            model = fresh_model()
            train(model, data, args.epochs, lam=lam, phase=f"{method} {lam:g}",
                  penalty_fn=lambda: sparsity_penalty(model, args.arch, method), **hp)
            rows.append({"lam": lam, "acc": evaluate(model, data, **ev),
                         "acc_pruned": pruned_acc(model, method)})
            del model

        positive = [r["lam"] for r in rows if r["lam"] > 0]
        if not positive:
            sys.exit("--lams needs at least one value above 0")
        if not any(r["lam"] > 0 for r in rows):
            sys.exit("Give at least one lambda > 0 in --lams.")
        ok = [r["lam"] for r in rows if r["lam"] > 0 and r["acc"] >= ref_acc - args.tolerance]
        if ok:
            chosen = max(ok)
        else:
            chosen = min(positive)
            print(f"WARNING: no lambda kept accuracy within {args.tolerance} points; "
                  f"using the smallest one tried ({chosen:g}). Consider smaller values.")

        print(f"\n{args.arch} {method}: reference accuracy {ref_acc:.2f}%")
        print(f"{'lambda':>8}  {'acc':>7}  {'acc after ' + str(args.prune_at) + '% cut':>20}")
        for r in rows:
            mark = "  <- chosen" if r["lam"] == chosen else ""
            print(f"{r['lam']:>8g}  {r['acc']:>6.2f}%  {r['acc_pruned']:>19.2f}%{mark}")
            append_csv(os.path.join(args.lambda_dir, "sweep_log.csv"),
                       {"arch": args.arch, "method": method, "epochs": args.epochs, **r})

        os.makedirs(args.lambda_dir, exist_ok=True)
        with open(os.path.join(args.lambda_dir, f"{args.arch}_{method}.json"), "w") as f:
            json.dump({"arch": args.arch, "method": method, "lam": chosen,
                       "rule": f"largest lambda within {args.tolerance} pt of lambda=0 after "
                               f"{args.epochs} epochs",
                       "reference_acc": ref_acc, "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
