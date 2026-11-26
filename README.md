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

## Uploading a model

```bash
python scripts/upload_weights.py checkpoints/sparse/resnet18_filter_60.pt   # goes to sparse/
python scripts/upload_weights.py checkpoints/dense/resnet18.pt --folder dense
```

The script checks the filename against the naming scheme and that the file is a `state_dict`.
Save models with `torch.save(model.state_dict(), path)`.

## Layout

```
cifar10_models/   model definitions copied from huyvnphan/PyTorch_CIFAR10 (MIT, see its LICENSE)
config.py         Hub repo id, naming scheme, normalization, build_model / load_model
scripts/          download_weights.py, upload_weights.py
```
