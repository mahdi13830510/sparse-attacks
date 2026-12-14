"""Run one attack configuration and log its attack success rate (ASR)."""
import os
import time

import torch

from attacks import (check_constraints, learn_mask, pgd_fixed_mask, random_mask,
                     topk_mask)
from data import load_test_tensors, load_val_tensors
from gradcam import GradCAM, score_function
from models import build_model
from utils import append_json_line, load_checkpoint


def load_model(args, device):
    """Build ResNet-18 and load the clean checkpoint.

    Args:
        args (Namespace): Needs checkpoint.
        device (str): "cpu" or "cuda".

    Returns:
        nn.Module: The model in eval mode with gradients of its weights off.
    """
    model = build_model("resnet18").to(device)
    load_checkpoint(args.checkpoint, model, device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def clean_predictions(model, x, checkpoint, batch=500, split="test"):
    """Predictions of the clean model on the test set, cached next to the checkpoint.

    Args:
        model (nn.Module): Classifier.
        x (Tensor): Test images.
        checkpoint (str): Path of the loaded weights; the cache is tied to it.
        batch (int): Evaluation batch size.
        split (str): Name of the split, part of the cache file name.

    Returns:
        Tensor: Predicted labels (N,).
    """
    cache = f"{checkpoint}.{split}pred"
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(checkpoint):
        return torch.load(cache)
    pred = torch.cat([model(x[i:i + batch].to(next(model.parameters()).device)).argmax(1).cpu()
                      for i in range(0, len(x), batch)])
    torch.save(pred, cache)
    return pred


def correct_subset(pred, y, n, seed):
    """Pick n correctly classified test images at random (fixed seed).

    Args:
        pred (Tensor): Clean predictions on the test set (N,).
        y (Tensor): Test labels (N,).
        n (int): Number of images; -1 keeps all correctly classified ones.
        seed (int): Seed of the random choice.

    Returns:
        tuple[Tensor, float]: Sorted test-set indices of the chosen images,
        and the clean accuracy on the whole test set.
    """
    correct = (pred == y).nonzero()[:, 0]
    acc = len(correct) / len(y)
    if n < 0 or n >= len(correct):
        return correct, acc
    g = torch.Generator().manual_seed(seed)
    pick = correct[torch.randperm(len(correct), generator=g)[:n]]
    return pick.sort().values, acc


def gradcam_scores(cam, x, y, t, goal, targeted_kind):
    """Grad-CAM pixel scores used to rank pixels for the mask.

    Untargeted: Grad-CAM of the true class, i.e. the pixels the model uses
    as evidence for y. Targeted: by default Grad-CAM of the margin z_t - z_y
    (see the report for why); "true" and "target" are kept for the ablation.

    Args:
        cam (GradCAM): Grad-CAM object bound to the chosen layer.
        x (Tensor): Images (B, 3, H, W).
        y, t (Tensor): True and target labels (B,).
        goal (str): "untargeted" or "targeted".
        targeted_kind (str): "true", "target" or "margin".

    Returns:
        Tensor: Scores (B, H, W), before ReLU.
    """
    kind = "true" if goal == "untargeted" else targeted_kind
    return cam(x, score_function(kind, y, t))[0]


def config_name(args):
    """Short identifier of one attack configuration, used in file names."""
    name = f"{args.attack}_{args.goal}_rho{int(round(args.rho * 100))}"
    if args.attack == "learned":
        name += f"_init-{args.init}"
    uses_cam = args.attack == "gradcam" or (args.attack == "learned" and args.init == "gradcam")
    if uses_cam and args.goal == "targeted":
        name += f"_cam-{args.targeted_cam}"
    if uses_cam and args.cam_layer != "layer4":
        name += f"_{args.cam_layer}"
    return name


def run_attack(args, device):
    """Attack the chosen images with one configuration and log the ASR.

    Writes one line to results/asr.jsonl and saves the masks, clean and
    adversarial images of the first 8 images to results/samples/<name>.pt.

    Args:
        args (Namespace): All attack arguments (see parameters.py).
        device (str): "cpu" or "cuda".
    """
    model = load_model(args, device)
    if args.attack_split == "test":
        x_all, y_all = load_test_tensors(args.data_root)
    else:
        x_all, y_all = load_val_tensors(args.data_root, args.split_seed)
    pred = clean_predictions(model, x_all, args.checkpoint, split=args.attack_split)
    idx, clean_acc = correct_subset(pred, y_all, args.n_images, args.seed)
    layer = getattr(model, args.cam_layer)
    cam = GradCAM(model, layer)
    k = int(round(args.rho * 32 * 32))
    gen = torch.Generator().manual_seed(args.seed + 1)
    torch.manual_seed(args.seed + 2)   # random start of delta
    name = config_name(args)
    t0 = time.time()
    successes, keep = [], {}
    for start in range(0, len(idx), args.attack_batch):
        b_idx = idx[start:start + args.attack_batch]
        x, y = x_all[b_idx].to(device), y_all[b_idx].to(device)
        t = (y + 1) % 10
        if args.attack == "gradcam":
            mask = topk_mask(gradcam_scores(cam, x, y, t, args.goal, args.targeted_cam), k)
            delta0 = None
        elif args.attack == "random":
            mask = random_mask((len(x), 32, 32), k, gen).to(device)
            delta0 = None
        else:
            if args.init == "gradcam":
                init = gradcam_scores(cam, x, y, t, args.goal, args.targeted_cam)
            else:
                init = torch.rand((len(x), 32, 32), generator=gen).to(device)
            mask, delta0 = learn_mask(model, x, y, t, k, args.goal, args.eps,
                                      args.step_size, init, args.mask_steps,
                                      args.mask_lr, args.tau_start, args.tau_end)
        x_adv, ok = pgd_fixed_mask(model, x, y, t, mask, args.goal, args.eps,
                                   args.steps, args.step_size, delta0)
        check_constraints(x, x_adv, mask, k, args.eps)
        successes.append(ok.cpu())
        if start == 0:
            # clone() so that only 8 images are saved, not the whole batch storage
            keep = {k: v[:8].clone().cpu() for k, v in
                    dict(index=b_idx, x=x, x_adv=x_adv, mask=mask, success=ok).items()}
        print(f"{name}: {start + len(x)}/{len(idx)} done, "
              f"running ASR {torch.cat(successes).float().mean():.3f}", flush=True)
    succ = torch.cat(successes)
    budget = args.steps + (args.mask_steps if args.attack == "learned" else 0)
    rec = dict(name=name, split=args.attack_split, attack=args.attack, goal=args.goal,
               rho=args.rho, k=k,
               init=args.init if args.attack == "learned" else None,
               targeted_cam=args.targeted_cam if args.goal == "targeted" else "true",
               cam_layer=args.cam_layer, eps=args.eps, steps=args.steps,
               mask_steps=args.mask_steps if args.attack == "learned" else 0,
               grad_budget=budget, n=len(succ), asr=succ.float().mean().item(),
               n_success=int(succ.sum()), clean_acc=clean_acc,
               seconds=time.time() - t0)
    append_json_line(os.path.join(args.results_dir, "asr.jsonl"), rec)
    os.makedirs(os.path.join(args.results_dir, "samples"), exist_ok=True)
    torch.save(keep, os.path.join(args.results_dir, "samples", f"{name}.pt"))
    print(rec, flush=True)
