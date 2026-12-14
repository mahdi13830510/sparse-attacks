"""Sparse attacks: PGD on delta for a fixed mask, and a learnable mask.

Every image lives in [0, 1]. A pixel mask m has shape (B, H, W) and is
shared by the three colour channels; x' = clip(x + m * delta, 0, 1) with
|delta| <= eps in every channel.
"""
import math

import torch
import torch.nn.functional as F


def topk_mask(scores, k):
    """Binary mask that keeps the k highest-scoring pixels of each image.

    Args:
        scores (Tensor): Pixel scores (B, H, W).
        k (int): Number of pixels to keep.

    Returns:
        Tensor: Float mask (B, H, W) with exactly k ones per image.
    """
    b, h, w = scores.shape
    idx = scores.flatten(1).topk(k, dim=1).indices
    m = torch.zeros(b, h * w, device=scores.device)
    m.scatter_(1, idx, 1.0)
    return m.view(b, h, w)


def random_mask(shape, k, generator):
    """Mask with k pixels chosen uniformly at random per image.

    Args:
        shape (tuple[int, int, int]): (B, H, W).
        k (int): Number of pixels per image.
        generator (torch.Generator): Source of randomness, for reproducibility.

    Returns:
        Tensor: Float mask (B, H, W).
    """
    return topk_mask(torch.rand(shape, generator=generator), k)


def attack_loss(logits, y, t, goal):
    """Per-image loss that the attacker wants to maximise.

    Args:
        logits (Tensor): Model output (B, K).
        y (Tensor): True labels (B,).
        t (Tensor): Target labels (B,), used only when goal is "targeted".
        goal (str): "untargeted" (push away from y) or "targeted" (pull to t).

    Returns:
        Tensor: Loss per image (B,).
    """
    if goal == "untargeted":
        return F.cross_entropy(logits, y, reduction="none")
    return -F.cross_entropy(logits, t, reduction="none")


def is_success(logits, y, t, goal):
    """Whether each prediction meets the attack goal.

    Args:
        logits (Tensor): Model output (B, K).
        y (Tensor): True labels (B,).
        t (Tensor): Target labels (B,).
        goal (str): "untargeted" or "targeted".

    Returns:
        Tensor: Boolean (B,).
    """
    pred = logits.argmax(1)
    return pred != y if goal == "untargeted" else pred == t


def apply(x, mask, delta):
    """Form the adversarial image x' = clip(x + m * delta, 0, 1)."""
    return (x + mask[:, None] * delta).clamp(0, 1)


def pgd_fixed_mask(model, x, y, t, mask, goal, eps, steps, step_size, delta0=None):
    """L-inf PGD on delta with the pixel mask held fixed.

    The attack keeps, for every image, the first iterate that succeeds, so a
    later step cannot undo a success. Without a success the last iterate is
    returned.

    Args:
        model (nn.Module): Classifier in eval mode, input in [0, 1].
        x (Tensor): Clean images (B, 3, H, W).
        y, t (Tensor): True and target labels (B,).
        mask (Tensor): Binary mask (B, H, W).
        goal (str): "untargeted" or "targeted".
        eps (float): L-inf bound on delta.
        steps (int): Number of gradient steps.
        step_size (float): Step of the signed-gradient update.
        delta0 (Tensor | None): Starting perturbation; random in [-eps, eps] if None.

    Returns:
        tuple[Tensor, Tensor]: Adversarial images (B, 3, H, W) and success flags (B,).
    """
    delta = torch.empty_like(x).uniform_(-eps, eps) if delta0 is None else delta0.clone()
    best = apply(x, mask, delta).detach()
    done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for _ in range(steps):
        delta.requires_grad_(True)
        x_adv = apply(x, mask, delta)
        logits = model(x_adv)
        ok = is_success(logits, y, t, goal)
        new = ok & ~done
        best[new] = x_adv[new].detach()
        done |= ok
        if bool(done.all()):
            break
        grad = torch.autograd.grad(attack_loss(logits, y, t, goal).sum(), delta)[0]
        delta = (delta.detach() + step_size * grad.sign()).clamp(-eps, eps)
    with torch.no_grad():
        x_adv = apply(x, mask, delta)
        ok = is_success(model(x_adv), y, t, goal)
        new = ok & ~done
        best[new] = x_adv[new]
        best[~(done | ok)] = x_adv[~(done | ok)]
        done |= ok
    return best, done


def learn_mask(model, x, y, t, k, goal, eps, step_size, init_scores, mask_steps,
               mask_lr, tau_start, tau_end):
    """Learn a per-image mask together with delta (Part B).

    Each pixel has a real score s. In the forward pass the mask is the hard
    top-k of s, so every iterate already satisfies the budget and is a valid
    binary-mask attack. In the backward pass the gradient flows through a
    soft mask sigmoid((s - s_k) / tau), where s_k is the k-th largest score
    (straight-through estimator). tau is annealed geometrically from
    tau_start to tau_end, so early on many pixels receive gradient and at the
    end only pixels near the top-k boundary do. s is updated with Adam;
    delta with signed-gradient steps over the whole image, so pixels that are
    currently off still carry a sensible perturbation if they are switched on.

    Args:
        model (nn.Module): Classifier in eval mode.
        x (Tensor): Clean images (B, 3, H, W).
        y, t (Tensor): True and target labels (B,).
        k (int): Pixel budget.
        goal (str): "untargeted" or "targeted".
        eps (float): L-inf bound on delta.
        step_size (float): Step of the delta update.
        init_scores (Tensor): Initial scores (B, H, W), e.g. Grad-CAM or noise.
        mask_steps (int): Number of joint updates.
        mask_lr (float): Adam learning rate for s.
        tau_start, tau_end (float): Temperature schedule of the soft mask.

    Once an image is fooled, its scores and delta are frozen, so its final
    top-k mask is exactly the mask that fooled the model.

    The ASR is not taken from this function. The caller binarises s with
    top-k and then runs pgd_fixed_mask with that final mask, starting from
    the returned delta; only that result counts.

    Returns:
        tuple[Tensor, Tensor]: Final binary mask (B, H, W) and the delta reached.
    """
    b = len(x)
    s0 = init_scores.flatten(1)
    s0 = (s0 - s0.mean(1, keepdim=True)) / (s0.std(1, keepdim=True) + 1e-12)
    s = s0.view_as(init_scores).clone().requires_grad_(True)
    opt = torch.optim.Adam([s], lr=mask_lr)
    delta = torch.empty_like(x).uniform_(-eps, eps)
    done = torch.zeros(b, dtype=torch.bool, device=x.device)
    for i in range(mask_steps):
        tau = tau_start * (tau_end / tau_start) ** (i / max(mask_steps - 1, 1))
        flat = s.flatten(1)
        thr = flat.topk(k, dim=1).values[:, -1:].detach()
        hard = topk_mask(s.detach(), k)
        soft = torch.sigmoid((flat - thr) / tau).view_as(s)
        m = hard + soft - soft.detach()          # value = hard, gradient = soft
        delta.requires_grad_(True)
        x_adv = (x + m[:, None] * delta).clamp(0, 1)
        logits = model(x_adv)
        done |= is_success(logits, y, t, goal)
        if bool(done.all()):
            break
        loss = attack_loss(logits, y, t, goal).sum()
        g_s, g_x = torch.autograd.grad(loss, [s, x_adv])
        s_before = s.detach().clone()
        opt.zero_grad()
        s.grad = -g_s                            # Adam minimises, we maximise
        opt.step()
        with torch.no_grad():
            s[done] = s_before[done]             # freeze images already fooled
        # delta moves on all pixels using d loss / d x', not masked by m
        step = step_size * g_x.sign() * (~done).float()[:, None, None, None]
        delta = (delta.detach() + step).clamp(-eps, eps)
    return topk_mask(s.detach(), k), delta.detach()


def check_constraints(x, x_adv, mask, k, eps):
    """Assert that the adversarial images respect the threat model.

    Checks: values in [0, 1], at most k mask pixels per image, |x' - x| <= eps,
    and no change outside the mask in any channel.

    Args:
        x, x_adv (Tensor): Clean and adversarial images (B, 3, H, W).
        mask (Tensor): Binary mask (B, H, W).
        k (int): Pixel budget.
        eps (float): L-inf bound.
    """
    diff = (x_adv - x).abs()
    assert x_adv.min() >= 0 and x_adv.max() <= 1
    assert bool(((mask == 0) | (mask == 1)).all())
    assert int(mask.flatten(1).sum(1).max()) <= k
    assert float(diff.max()) <= eps + 1e-6
    outside = diff.amax(1) * (1 - mask)
    assert float(outside.max()) == 0.0
    assert math.isfinite(float(diff.sum()))
