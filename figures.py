"""Figures and tables for the report. Every figure can be regenerated from here."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from attacks import topk_mask
from data import CLASSES, load_test_tensors
from experiments import clean_predictions, correct_subset, load_model
from gradcam import GradCAM, relu_normalise, score_function
from utils import read_json_lines


def _img(x):
    """(3, H, W) tensor in [0, 1] -> (H, W, 3) array for imshow."""
    return x.permute(1, 2, 0).cpu().numpy()


def show_masks(args, device):
    """Grad-CAM maps and the resulting masks for n_show test images (Part A, task 1).

    Columns: image, Grad-CAM of the true class, the masks at 25% and 50% built
    from it (used for both the untargeted and the targeted attack), Grad-CAM
    of the target class, the signed (pre-ReLU) map of the margin z_t - z_y
    with blue = negative, and the 25% mask this margin map would give.
    Saved to results/figures/gradcam_masks.pdf.

    Args:
        args (Namespace): Needs checkpoint, data_root, cam_layer, seed, n_show
            and results_dir.
        device (str): "cpu" or "cuda".
    """
    model = load_model(args, device)
    x_all, y_all = load_test_tensors(args.data_root)
    pred = clean_predictions(model, x_all, args.checkpoint)
    idx, _ = correct_subset(pred, y_all, args.n_images, args.seed)
    idx = idx[:args.n_show]
    x, y = x_all[idx].to(device), y_all[idx].to(device)
    t = (y + 1) % 10
    cam = GradCAM(model, getattr(model, args.cam_layer))
    cam_true, low = cam(x, score_function("true", y, t))
    cam_tgt, _ = cam(x, score_function("target", y, t))
    cam_marg, _ = cam(x, score_function("margin", y, t))
    cols = ["image", r"Grad-CAM $z_y$", "mask 25%", "mask 50%",
            r"Grad-CAM $z_t$", r"$z_t - z_y$ (signed)", "margin mask 25%"]
    fig, axes = plt.subplots(len(idx), len(cols), figsize=(1.45 * len(cols), 1.5 * len(idx)))
    for r in range(len(idx)):
        m = cam_marg[r]
        lim = float(m.abs().max())
        panels = [
            ("img", _img(x[r])),
            ("cam", relu_normalise(cam_true)[r]),
            ("mask", topk_mask(cam_true, 256)[r]),
            ("mask", topk_mask(cam_true, 512)[r]),
            ("cam", relu_normalise(cam_tgt)[r]),
            ("signed", m / lim),
            ("mask", topk_mask(cam_marg, 256)[r]),
        ]
        for c, (kind, data) in enumerate(panels):
            ax = axes[r, c]
            ax.axis("off")
            if kind == "img":
                ax.imshow(data)
                ax.set_title(f"{CLASSES[y[r]]} -> {CLASSES[t[r]]}", fontsize=6)
            elif kind == "cam":
                ax.imshow(_img(x[r]))
                ax.imshow(data.cpu().numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
            elif kind == "signed":
                ax.imshow(data.cpu().numpy(), cmap="coolwarm", vmin=-1, vmax=1)
            else:
                ax.imshow(data.cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            if r == 0:
                ax.set_title(cols[c] if c else ax.get_title(), fontsize=6.5)
    fig.suptitle(f"Grad-CAM on {args.cam_layer} ({tuple(low.shape[1:])} map, "
                 "bilinearly upsampled); white = pixel may change; target t = (y+1) mod 10", fontsize=7)
    fig.tight_layout()
    out = os.path.join(args.results_dir, "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "gradcam_masks.pdf"))
    fig.savefig(os.path.join(out, "gradcam_masks.png"), dpi=200)
    plt.close(fig)


def side_by_side(args, device=None):
    """Grad-CAM mask next to the learned masks for 3 images (Part B, task 3).

    Uses the samples saved by run_attack at rho = args.rho for both goals.
    Saved to results/figures/learned_vs_gradcam.pdf.

    Args:
        args (Namespace): Needs results_dir, rho, cam_layer and targeted_cam.
        device: Unused; kept so main.py can call all figure functions alike.
    """
    r = int(round(args.rho * 100))
    suffix = "" if args.cam_layer == "layer4" else f"_{args.cam_layer}"
    def load(n):
        """Load the saved samples of run n (Grad-CAM based runs carry the layer suffix)."""
        if not n.startswith("random") and "init-random" not in n:
            n += suffix
        return torch.load(os.path.join(args.results_dir, "samples", f"{n}.pt"))
    cols, runs = ["image"], []
    for goal, g in (("untargeted", "U"), ("targeted", "T")):
        c = "" if goal == "untargeted" else f"_cam-{args.targeted_cam}"
        for name, label in ((f"gradcam_{goal}_rho{r}{c}", "Grad-CAM"),
                            (f"learned_{goal}_rho{r}_init-gradcam{c}", "learned (GC init)"),
                            (f"learned_{goal}_rho{r}_init-random", "learned (rand init)")):
            runs.append(load(name))
            cols.append(f"{g}: {label}")
    x = runs[0]["x"]
    _, y_all = load_test_tensors(args.data_root)
    y = y_all[runs[0]["index"]]
    fig, axes = plt.subplots(3, len(cols), figsize=(1.5 * len(cols), 1.75 * 3))
    for i in range(3):
        axes[i, 0].imshow(_img(x[i]))
        axes[i, 0].set_title(f"{CLASSES[y[i]]}", fontsize=7)
        for c, run in enumerate(runs, start=1):
            axes[i, c].imshow(run["mask"][i].numpy(), cmap="gray", vmin=0, vmax=1)
            mark = "fooled" if bool(run["success"][i]) else "not fooled"
            axes[i, c].set_title(f"{cols[c]}\n{mark}" if i == 0 else mark, fontsize=6)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(f"rho = {r}%: Grad-CAM mask vs. learned masks (U = untargeted, "
                 "T = targeted)", fontsize=7.5)
    fig.tight_layout()
    out = os.path.join(args.results_dir, "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "learned_vs_gradcam.pdf"))
    fig.savefig(os.path.join(out, "learned_vs_gradcam.png"), dpi=200)
    plt.close(fig)


def make_tables(args):
    """Write the ASR tables of Part A and Part B to results/tables.md.

    If a configuration was run more than once, the last line of asr.jsonl wins.

    Args:
        args (Namespace): Needs results_dir, cam_layer and targeted_cam (the
            choices the main runs used, so the right runs are picked).
    """
    recs = {}
    for rec in read_json_lines(os.path.join(args.results_dir, "asr.jsonl")):
        recs[rec["name"]] = rec
    suffix = "" if args.cam_layer == "layer4" else f"_{args.cam_layer}"
    def cell(name):
        """Format the ASR of one run as 'percent (successes/total)', '-' if missing."""
        rec = recs.get(name)
        if rec is None:
            rec = recs.get(name + suffix)
        return "-" if rec is None else f"{100 * rec['asr']:.1f} ({rec['n_success']}/{rec['n']})"
    rows = [("Random mask", "random_{g}_rho{r}"),
            ("Grad-CAM mask", "gradcam_{g}_rho{r}{c}"),
            ("Learned, Grad-CAM init", "learned_{g}_rho{r}_init-gradcam{c}"),
            ("Learned, random init", "learned_{g}_rho{r}_init-random")]
    lines = ["| Mask | U, 25% | U, 50% | T, 25% | T, 50% |", "|---|---|---|---|---|"]
    for label, pat in rows:
        cells = [cell(pat.format(g=g, r=r, c="" if g == "untargeted" else f"_cam-{args.targeted_cam}"))
                 for g in ("untargeted", "targeted") for r in (25, 50)]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Targeted Grad-CAM variants (ablation):", "",
              "| Score for Grad-CAM | T, 25% | T, 50% |", "|---|---|---|"]
    for kind, suffix in (("true class z_y", "_cam-true"), ("target class z_t", "_cam-target"),
                         ("margin z_t - z_y", "_cam-margin")):
        lines.append(f"| {kind} | " + " | ".join(
            cell(f"gradcam_targeted_rho{r}{suffix}") for r in (25, 50)) + " |")
    lines.append("| learned, margin init | " + " | ".join(
        cell(f"learned_targeted_rho{r}_init-gradcam_cam-margin") for r in (25, 50)) + " |")
    lines.append("| dense (rho = 100%), U / T | " + " | ".join(
        cell(f"random_{g}_rho100") for g in ("untargeted", "targeted")) + " |")
    lines += ["", "All runs:", ""] + [str(v) for v in recs.values()]
    path = os.path.join(args.results_dir, "tables.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:17]))


def plot_training(args):
    """Training curves of the clean model from results/train_log.jsonl.

    Args:
        args (Namespace): Needs results_dir.
    """
    log = read_json_lines(os.path.join(args.results_dir, "train_log.jsonl"))
    ep = [r["epoch"] for r in log]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    axes[0].plot(ep, [r["train_loss"] for r in log], label="train")
    axes[0].plot(ep, [r["val_loss"] for r in log], label="val")
    axes[0].plot(ep, [r["test_loss"] for r in log], label="test")
    axes[0].set_ylabel("loss")
    axes[1].plot(ep, [r["val_acc"] for r in log], label="val")
    axes[1].plot(ep, [r["test_acc"] for r in log], label="test")
    axes[1].set_ylabel("accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(args.results_dir, "figures")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "training_curves.pdf"))
    plt.close(fig)
