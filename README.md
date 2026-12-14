# Sparse adversarial attacks with Grad-CAM and learnable masks

EE 48012 / 58012, Graded Assignment 1. CIFAR-10, ResNet-18 (CIFAR stem), PyTorch.

The attack may change at most k = ρ·32·32 pixels, with one mask shared by the
three colour channels. Each changed value moves by at most ε = 2/255 in [0, 1]
pixel space. The model normalises its input inside `forward`, so all attacks
work on [0, 1] images and ε is measured where the assignment asks.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "from torchvision.datasets import CIFAR10; CIFAR10('../data', download=True)"
```

CIFAR-10 is read from `../data/cifar-10-batches-py`. Use `--data-root` to point somewhere else.
Every command below runs from the repository root. Outputs go to `results/`
(logs, tables, figures) and `checkpoints/` (weights). A GPU is used automatically when available.

The quickest way to reproduce everything is `kaggle_notebook.ipynb`. It is the
exact notebook that produced the numbers in the report (Kaggle, one Tesla T4),
and it still has its outputs. On Kaggle, turn on a GPU and Internet, then run all
cells. It takes about 2 hours.

## Layout

| File | What it does |
|---|---|
| `main.py` | entry point, dispatches on `--mode` |
| `parameters.py` | every command-line argument and its default |
| `data.py` | CIFAR-10 loaders (fixed 45k/5k/10k split), test and validation images as tensors |
| `models/resnet.py` | ResNet-18 with a 3×3 stride-1 stem and no max-pool, written by hand |
| `train.py`, `test.py` | one training epoch + the epoch loop, and evaluation |
| `gradcam.py` | Grad-CAM for any per-image score (true logit, target logit, margin) |
| `attacks.py` | top-k / random masks, PGD with a fixed mask, learnable mask, constraint check |
| `experiments.py` | runs one attack configuration and appends its ASR to `<results-dir>/asr.jsonl` |
| `figures.py` | all figures and the ASR tables |
| `run_all.sh` | every command below, in order |
| `kaggle_notebook.ipynb` | the run behind the report, with outputs |

Defaults match the report: 40 training epochs; Grad-CAM on `layer4` (4×4 map);
the targeted mask uses the true-class map (`--targeted-cam true`); ε = 2/255;
PGD step 0.5/255; attacks run on **all** correctly classified test images
(`--n-images -1`, 9,383 images for the reported model).

## Commands for every number, table and figure

### Clean model (report Sec. 1)

```bash
python main.py --mode train --epochs 40     # writes checkpoints/resnet18_cifar10.pt (best val epoch)
python main.py --mode test                  # prints test accuracy (93.83%)
python main.py --mode curves                # results/figures/training_curves.pdf
```

### Table 1: design choices on 500 validation images (held out from training)

```bash
T="--attack-split val --n-images 500 --results-dir results/tuning --steps 50"
python main.py --mode attack $T --attack gradcam --goal untargeted --cam-layer layer2   # also layer3, layer4
python main.py --mode attack $T --attack random  --goal untargeted
python main.py --mode attack $T --attack gradcam --goal targeted --rho 0.25 --targeted-cam true  # also target, margin; rho 0.5
python main.py --mode tables --results-dir results/tuning
```

### Table 2: ASR of all masks on the test set (Part A and Part B)

Run each line for `--goal untargeted` and `--goal targeted`, and for `--rho 0.25` and `--rho 0.5`:

```bash
python main.py --mode attack --attack gradcam --goal untargeted --rho 0.25 --steps 50
python main.py --mode attack --attack random  --goal untargeted --rho 0.25 --steps 50
python main.py --mode attack --attack learned --init gradcam --goal untargeted --rho 0.25 --mask-steps 30 --steps 20
python main.py --mode attack --attack learned --init random  --goal untargeted --rho 0.25 --mask-steps 30 --steps 20
```

Dense reference (ρ = 100%):

```bash
python main.py --mode attack --attack random --goal untargeted --rho 1.0 --steps 50   # and --goal targeted
```

### Table 3: which score the targeted Grad-CAM mask uses

```bash
python main.py --mode attack --attack gradcam --goal targeted --rho 0.25 --steps 50 --targeted-cam target  # also margin; rho 0.5
python main.py --mode attack --attack learned --init gradcam --goal targeted --rho 0.25 \
    --mask-steps 30 --steps 20 --targeted-cam margin                                        # also rho 0.5
```

Collect everything into `results/tables.md`:

```bash
python main.py --mode tables
```

### Figures

```bash
python main.py --mode show-masks               # Fig. 1: results/figures/gradcam_masks.pdf
python main.py --mode side-by-side --rho 0.25  # Fig. 2: results/figures/learned_vs_gradcam.pdf (needs the Table 2 runs)
```

`bash run_all.sh` runs all of the above in order.

## Results in this repository

- `results/asr.jsonl` has one line per test-set run (ASR, successes, settings, time). `results/tuning/asr.jsonl` holds the validation runs, and `results/tables.md` has all tables.
- `results/train_log.jsonl` holds the per-epoch loss, accuracy, learning rate and gradient norm. `results/run_log.txt` has the full console output of the Kaggle run.
- `results/choices.json` records the layer and targeted score that the notebook picked from the validation runs. `results/mask_overlap.json` records how much of the Grad-CAM mask the learned mask keeps.
- `checkpoints/resnet18_cifar10.pt` holds the trained weights (epoch 39, best validation accuracy, optimiser state stripped).

## Notes

- Every attack batch goes through `attacks.check_constraints`. It asserts that x' ∈ [0, 1], that the mask is binary with at most k pixels, that |x' − x| ≤ ε, and that nothing changes outside the mask in any channel.
- Every method gets 50 gradient evaluations per image. Part A spends them all on PGD. Part B spends 30 on joint (mask, δ) updates and 20 on PGD with the final binary mask. The ASR of Part B is computed only from that last stage, with the final binary mask.
- `--attack-split val` attacks the 5k validation images instead of the test set. The train/val split is fixed by `--split-seed` (default 0).
