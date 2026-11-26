"""ResNet-50 binary defect classifier (OK=0 / NG=1) and its Predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from industrial_ad.common.predictor import Predictor
from industrial_ad.supervised.dataset import build_transforms
from industrial_ad.supervised.gradcam import GradCAM

NUM_CLASSES = 2  # two logits + softmax, so P(NG) = softmax(logits)[:, 1]
NG_CLASS = 1


def build_resnet50(pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained ResNet-50 with its 1000-class head replaced by a 2-class head."""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    # Only the last layer is new; the backbone keeps its ImageNet features and is fine-tuned.
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def load_resnet50(ckpt_path: str | Path,
                  device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model from a checkpoint saved by ``train.py``.

    Returns (model in eval mode, training config dict).
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_resnet50(pretrained=False)  # weights come from the checkpoint
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt["config"]


class ResNetPredictor(Predictor):
    """score = P(NG) from the classifier; anomaly_map = Grad-CAM of the NG class on layer4."""

    def __init__(self, ckpt_path: str | Path, threshold: float | None = None,
                 device: str | torch.device | None = None) -> None:
        super().__init__(threshold)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.config = load_resnet50(ckpt_path, self.device)
        # Same preprocessing as validation during training (no augmentation).
        self.transform = build_transforms(train=False, image_size=self.config["image_size"])
        self.cam = GradCAM(self.model, self.model.layer4)

    def _score_and_map(self, img: np.ndarray) -> tuple[float, np.ndarray]:
        scores, maps = self._score_and_map_batch([img])
        return scores[0], maps[0]

    def _score_and_map_batch(self, imgs: list[np.ndarray]) -> tuple[list[float], list]:
        # Every image is resized to image_size, so they stack into one batch -> one forward.
        x = torch.stack([self.transform(Image.fromarray(img)) for img in imgs]).to(self.device)
        logits, cam = self.cam(x, class_idx=NG_CLASS)
        scores = torch.softmax(logits, dim=1)[:, NG_CLASS].cpu().tolist()
        return scores, list(cam.cpu().numpy())
