"""Grad-CAM: where in the image did the classifier look when it said "defective"?

For a target class c and a conv layer with feature maps A_k (k = channel):
    w_k = mean over pixels of d(logit_c) / d(A_k)        how much channel k pushes towards c
    cam = ReLU( sum_k w_k * A_k )                         keep only evidence *for* c

On ResNet-50 ``layer4`` the map is 7 x 7 for a 224 input; it is upsampled to the image size
by the shared Predictor.

Written by hand instead of using the grad-cam package because that package min-max
normalizes every map to [0, 1] per image. Then a clean image's map looks as "hot" as a
defective one's, which breaks pixel-level metrics computed across images. Here the raw
magnitude is kept.
"""

from __future__ import annotations

import torch
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module) -> None:
        self.model = model
        self._activation: torch.Tensor | None = None
        self._hook = layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output) -> None:
        self._activation = output

    @torch.enable_grad()  # works even if the caller is inside torch.no_grad()
    def __call__(self, x: torch.Tensor, class_idx: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits (B, C), cam (B, h, w)) for a batch of preprocessed images."""
        logits = self.model(x)
        act = self._activation
        # Gradient of the target logit w.r.t. the feature maps only (model weights untouched).
        grads, = torch.autograd.grad(logits[:, class_idx].sum(), act)
        weights = grads.mean(dim=(2, 3), keepdim=True)          # (B, K, 1, 1)
        cam = torch.relu((weights * act).sum(dim=1))            # (B, h, w)
        return logits.detach(), cam.detach()

    def remove(self) -> None:
        """Detach the hook from the model."""
        self._hook.remove()
