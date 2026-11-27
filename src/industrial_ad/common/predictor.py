"""Shared ``predict()`` interface: every model (supervised or anomaly) returns the same dict.

    predictor.predict(img_rgb_uint8) -> {
        "score":       float,                       higher = more anomalous
        "anomaly_map": float32 array, H x W,        same size as the input image
        "label":       "OK" | "NG",                 NG when score >= threshold
    }

A model only implements ``_score_and_map``; input checks, resizing the map back to the input
size and the OK/NG decision live here, so they are identical for every model.

``predict`` returns the map at the *original* image size (for the demo overlay). Evaluation
needs every map at one fixed size, so ``predict_batch(imgs, out_size=(256, 256))`` resizes the
raw model map straight to that size (one resize, not original-size-then-256). A model can make
batches fast by overriding ``_score_and_map_batch``; by default it loops over single images.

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


def resize_map(anomaly_map: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    """Bilinearly resize a 2-D map to ``(H, W)`` (or ``size x size``) and return float32."""
    anomaly_map = np.asarray(anomaly_map, dtype=np.float32)
    if anomaly_map.ndim != 2:
        raise ValueError(f"anomaly map must be 2-D, got shape {anomaly_map.shape}")
    h, w = (size, size) if isinstance(size, int) else size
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

    def _score_and_map_batch(self, imgs: list[np.ndarray]) -> tuple[list[float], list]:
        """Batch version of ``_score_and_map``. Override for speed (e.g. one GPU forward)."""
        results = [self._score_and_map(img) for img in imgs]
        return [r[0] for r in results], [r[1] for r in results]

    def predict_batch(self, imgs: list[np.ndarray],
                      out_size: int | tuple[int, int] | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Scores (N,) and maps (N, H, W) float32.

        ``out_size`` None -> each map at its image size (all images must then be the same size).
        """
        for img in imgs:
            check_image(img)
        scores, maps = self._score_and_map_batch(imgs)
        maps = [resize_map(m, out_size if out_size is not None else img.shape[:2])
                for m, img in zip(maps, imgs)]
        if len({m.shape for m in maps}) > 1:
            raise ValueError("images differ in size; pass out_size to get maps of one size")
        return np.asarray(scores, dtype=np.float64), np.stack(maps)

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
