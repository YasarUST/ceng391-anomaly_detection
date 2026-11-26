"""ResNet-50 binary defect classifier (OK=0 / NG=1)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

NUM_CLASSES = 2  # two logits + softmax, so P(NG) = softmax(logits)[:, 1]


def build_resnet50(pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained ResNet-50 with its 1000-class head replaced by a 2-class head."""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    # Only the last layer is new; the backbone keeps its ImageNet features and is fine-tuned.
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def load_resnet50(ckpt_path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Rebuild the model from a checkpoint saved by ``train.py`` and put it in eval mode."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_resnet50(pretrained=False)  # weights come from the checkpoint
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()
