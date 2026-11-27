"""Ground-truth mask loading shared by the anomaly runner and the re-evaluation script."""

from __future__ import annotations

import cv2
import numpy as np


def load_mask(path: str, size: int) -> np.ndarray:
    """Binary ``size x size`` mask; an empty path (normal image) gives an all-zero mask."""
    if not path:
        return np.zeros((size, size), dtype=np.uint8)
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return (cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
