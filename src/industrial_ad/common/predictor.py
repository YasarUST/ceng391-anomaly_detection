"""Shared ``predict()`` interface: every model (supervised or anomaly) returns the same dict.

    predictor.predict(img_rgb_uint8) -> {
        "score":       float,                       higher = more anomalous
        "anomaly_map": float32 array, H x W,        same size as the input image
        "label":       "OK" | "NG",                 NG when score >= threshold
    }

A model only implements ``_score_and_map``; input checks, resizing the map back to the input
size and the OK/NG decision live here, so they are identical for every model.

The threshold is not chosen here. It comes from outside (eval.threshold_from_normal on the
normal ``val`` scores), so all models are thresholded the same way. To collect those scores
before a threshold exists, call ``score_and_map`` instead of ``predict``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np


def check_image(img: np.ndarray) -> None:
    """Raise TypeError / ValueError unless ``img`` is an H x W x 3 uint8 RGB array."""
    if not isinstance(img, np.ndarray):
        raise TypeError(f"expected a numpy array, got {type(img).__name__}")
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8 pixels, got {img.dtype}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an H x W x 3 RGB image, got shape {img.shape}")


def resize_map(anomaly_map: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize a 2-D map to ``(H, W)`` and return it as float32."""
    anomaly_map = np.asarray(anomaly_map, dtype=np.float32)
    if anomaly_map.ndim != 2:
        raise ValueError(f"anomaly map must be 2-D, got shape {anomaly_map.shape}")
    h, w = size_hw
    if anomaly_map.shape == (h, w):
        return anomaly_map
    # cv2 takes (width, height) - the opposite order of numpy shapes.
    return cv2.resize(anomaly_map, (w, h), interpolation=cv2.INTER_LINEAR)


class Predictor(ABC):
    """Base class for all models. Subclasses implement ``_score_and_map`` only."""

    def __init__(self, threshold: float | None = None) -> None:
        self.threshold = threshold

    @abstractmethod
    def _score_and_map(self, img: np.ndarray) -> tuple[float, np.ndarray]:
        """Return (score, anomaly map at any resolution) for one checked RGB uint8 image."""

    def score_and_map(self, img: np.ndarray) -> tuple[float, np.ndarray]:
        """Score and anomaly map (resized to the input size), no threshold needed."""
        check_image(img)
        score, amap = self._score_and_map(img)
        return float(score), resize_map(amap, img.shape[:2])

    def predict(self, img: np.ndarray) -> dict:
        if self.threshold is None:
            raise ValueError("threshold is not set; pick it from val scores first "
                             "(eval.threshold_from_normal) or call score_and_map()")
        score, amap = self.score_and_map(img)
        return {"score": score, "anomaly_map": amap,
                "label": "NG" if score >= self.threshold else "OK"}
