"""Grad-CAM maps for a batch of images and an arbitrary per-image score."""
import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017) on one layer of a model.

    A forward hook keeps the layer's output A (B, C, h, w). For a per-image
    scalar score s (a logit, or a difference of logits) the channel weights
    are alpha_k = mean_ij ds/dA^k_ij and the map is sum_k alpha_k A^k.

    Args:
        model (nn.Module): The classifier, in eval mode.
        layer (nn.Module): Layer whose output is used, e.g. model.layer3.
    """

    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        """Forward hook: keep the layer output for the next __call__."""
        self.acts = output

    def __call__(self, x, score_fn, size=(32, 32)):
        """Compute the map before the ReLU, upsampled to the input size.

        The ReLU of Grad-CAM is left out here on purpose: the masks take the
        top-k pixels of this map, and the ordering of the positive part is the
        same with or without the ReLU, while the negative part still breaks
        ties when fewer than k pixels are positive. Use relu_normalise() for
        display.

        Args:
            x (Tensor): Images in [0, 1], shape (B, 3, H, W).
            score_fn (callable): Maps logits (B, K) to a score per image (B,).
            size (tuple[int, int]): Output resolution.

        Returns:
            tuple[Tensor, Tensor]: Upsampled map (B, H, W) and the raw
            low-resolution map (B, h, w).
        """
        self.model.eval()
        with torch.enable_grad():
            # the weights are frozen during attacks, so the input must carry
            # requires_grad for the hooked activations to be part of the graph
            logits = self.model(x.detach().requires_grad_(True))
            score = score_fn(logits)
            grads = torch.autograd.grad(score.sum(), self.acts)[0]
        alpha = grads.mean(dim=(2, 3), keepdim=True)
        cam = (alpha * self.acts).sum(dim=1).detach()
        up = F.interpolate(cam[:, None], size=size, mode="bilinear", align_corners=False)
        return up[:, 0], cam


def relu_normalise(cam):
    """Apply the Grad-CAM ReLU and min-max normalise each map to [0, 1].

    Args:
        cam (Tensor): Maps of shape (B, H, W).

    Returns:
        Tensor: Normalised maps of the same shape.
    """
    cam = cam.clamp(min=0)
    flat = cam.flatten(1)
    lo, hi = flat.min(1)[0], flat.max(1)[0]
    return ((flat - lo[:, None]) / (hi - lo + 1e-12)[:, None]).view_as(cam)


def score_function(kind, y, t):
    """Return the score Grad-CAM is computed for.

    Args:
        kind (str): "true" uses the logit of the true class y, "target" the
            logit of the target class t, "margin" the difference z_t - z_y.
        y (Tensor): True labels (B,).
        t (Tensor | None): Target labels (B,), needed for "target" and "margin".

    Returns:
        callable: logits (B, K) -> score (B,).
    """
    if kind == "true":
        return lambda z: z.gather(1, y[:, None])[:, 0]
    if kind == "target":
        return lambda z: z.gather(1, t[:, None])[:, 0]
    if kind == "margin":
        return lambda z: z.gather(1, t[:, None])[:, 0] - z.gather(1, y[:, None])[:, 0]
    raise ValueError(kind)
