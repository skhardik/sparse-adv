# sparse-adv

ECE 661 (Duke) team project: **Impacts of Model Sparsity on Adversarial Robustness**.
We measure how weight sparsity affects adversarial patch attack success rate on CIFAR-10,
using ResNet-18 and DenseNet-121 pruned with three sparsity methods at 20/40/60/80%.

This repo holds code only. Model weights live in the private Hugging Face repo
[`ece661sparseattack/modelss`](https://huggingface.co/ece661sparseattack/modelss)
and download into `checkpoints/` (gitignored). Never commit weights, data or tokens.

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell; on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
hf auth login                       # token from huggingface.co/settings/tokens ("Write" if you'll upload)
python scripts/download_weights.py --folder dense
```

You need to be a member of the `ece661sparseattack` org on Hugging Face to download.
On Colab, use `from huggingface_hub import login; login()` instead of `hf auth login`.

## Checkpoints

Every checkpoint is a `state_dict` (not a pickled model).

| Hub path | Meaning |
|---|---|
| `dense/resnet18.pt`, `dense/densenet121.pt` | Pretrained dense baselines (from [huyvnphan/PyTorch_CIFAR10](https://github.com/huyvnphan/PyTorch_CIFAR10)) |
| `dense/resnet18_ft.pt`, `dense/densenet121_ft.pt` | Dense fine-tuned controls: same training as the sparse models, but no penalty and no pruning |
| `sparse/{arch}_{method}_{sparsity}.pt` | Sparse models, e.g. `sparse/resnet18_filter_60.pt` |

- `arch`: `resnet18`, `densenet121`
- `method`: `l1` (unstructured), `filter` (filter group lasso), `channel` (channel group lasso)
- `sparsity`: `20`, `40`, `60`, `80`

Dense baselines, clean CIFAR-10 test accuracy: ResNet-18 93.07%, DenseNet-121 94.06%.

Download options:

```bash
python scripts/download_weights.py --folder sparse --match resnet18   # just the ResNet-18 sparse models
python scripts/download_weights.py --folder all
```

## Loading a model

```python
from config import load_model

model = load_model("checkpoints/dense/resnet18.pt").eval()   # arch is read from the filename
```

Inputs should be in [0, 1], then normalized with `config.CIFAR10_MEAN` / `config.CIFAR10_STD`.

## Training the sparse models

The easiest way is a Colab notebook: open `notebooks/resnet_sparse_training.ipynb` or
`notebooks/densenet_sparse_training.ipynb` in Colab, add an `HF_TOKEN` secret (write access), pick a
GPU and run all cells. Each notebook picks λ, trains all 12 sparse models plus the dense fine-tuned
control, uploads them to the Hub and checks that they load. Progress is saved to Google Drive, so
after a disconnect you just run it again.

The same steps from the command line:

```bash
python scripts/lambda_sweep.py --arch resnet18                      # picks λ per method -> results/lambda/
python scripts/train_sparse.py --arch resnet18 --method filter --lam auto --upload   # all 4 levels
python scripts/train_sparse.py --arch resnet18 --method dense --upload               # dense control
python scripts/evaluate_models.py --arch resnet18                   # clean accuracy + sparsity
```

`train_sparse.py` runs the penalty phase once per (arch, method), then prunes and fine-tunes each
level from it. Re-running a command resumes: finished models are skipped (`--overwrite` retrains).
Quick CPU check: add `--limit 256 --epochs-penalty 1 --epochs-finetune 1 --sparsity 80`.
How and why the models are made sparse is in `Sparsity Considerations.md` (section 4b).

## Uploading a model

```bash
python scripts/upload_weights.py checkpoints/sparse/resnet18_filter_60.pt   # goes to sparse/
python scripts/upload_weights.py checkpoints/dense/resnet18_ft.pt --folder dense
```

The script checks the filename against the naming scheme and that the file is a `state_dict`.
Save models with `torch.save(model.state_dict(), path)`.

## Layout

```
cifar10_models/   model definitions copied from huyvnphan/PyTorch_CIFAR10 (MIT, see its LICENSE)
config.py         Hub repo id, naming scheme, normalization, training defaults, build_model / load_model
sparsity/         prunable layers + masks, penalties, sparsity/FLOPs measurement
training.py       GPU data pipeline (CIFAR-10 kept on the GPU) and the training loop
scripts/          download/upload_weights.py, lambda_sweep.py, train_sparse.py, evaluate_models.py
notebooks/        Colab notebooks that train and upload all models for one architecture
```

## License

MIT, see [LICENSE](LICENSE). Code in `cifar10_models/` comes from huyvnphan/PyTorch_CIFAR10 and keeps its own MIT license.

The paper and supplementary material in [`paper/`](paper/) are © the authors and are not covered by the MIT license.

The MIT license covers the code in this repo. Model checkpoints are kept separately in the Hugging Face repo `ece661sparseattack/modelss` (see [Setup](#setup)); if you'd like access to them, feel free to reach out to the authors.
