"""Shared evaluation metrics: every model, anomaly or supervised, is scored with these functions.

Conventions
-----------
- Higher score = more anomalous.
- Image level: ``labels`` (N,) in {0, 1}, ``scores`` (N,) floats.
- Pixel level: ``masks`` (N, H, W) in {0, 1}, ``anomaly_maps`` (N, H, W) floats, same size.
- A sample is predicted anomalous when ``score >= threshold`` (same rule as scikit-learn).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score


def _binary_labels(labels) -> np.ndarray:
    labels = np.asarray(labels).astype(int).ravel()
    values = set(np.unique(labels).tolist())
    if not values <= {0, 1}:
        raise ValueError(f"labels must be 0/1, got {sorted(values)}")
    if values != {0, 1}:
        raise ValueError("need both normal (0) and anomalous (1) samples")
    return labels


def _pixel_inputs(masks, anomaly_maps) -> tuple[np.ndarray, np.ndarray]:
    masks = np.asarray(masks) > 0
    maps = np.asarray(anomaly_maps, dtype=np.float64)
    if masks.shape != maps.shape:
        raise ValueError(f"masks {masks.shape} and anomaly_maps {maps.shape} differ in shape")
    if masks.ndim != 3:
        raise ValueError(f"expected (N, H, W) arrays, got {masks.shape}")
    if not masks.any() or masks.all():
        raise ValueError("need both normal and defective pixels")
    return masks, maps


# ---------------------------------------------------------------- image level

def image_auroc(labels, scores) -> float:
    """Threshold-free: probability that a random defective image scores above a random normal one."""
    return float(roc_auc_score(_binary_labels(labels), np.asarray(scores, dtype=np.float64)))


def threshold_from_normal(normal_scores, quantile: float = 0.99) -> float:
    """Pick a threshold from normal-only validation scores (about 1 - quantile false alarms)."""
    return float(np.quantile(np.asarray(normal_scores, dtype=np.float64), quantile))


def f1_at_threshold(labels, scores, threshold: float) -> float:
    """F1 of the defective class at a fixed threshold (the honest, deployable number)."""
    preds = (np.asarray(scores, dtype=np.float64) >= threshold).astype(int)
    return float(f1_score(_binary_labels(labels), preds, zero_division=0))


def best_f1(labels, scores) -> tuple[float, float]:
    """Oracle F1: best threshold picked on the test set itself. An upper bound; report it as such."""
    precision, recall, thresholds = precision_recall_curve(_binary_labels(labels), scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.argmax(f1[:-1]))  # last point (recall 0) has no threshold
    return float(f1[i]), float(thresholds[i])


# ---------------------------------------------------------------- pixel level

def pixel_auroc(masks, anomaly_maps) -> float:
    """AUROC over all pixels of all images. Dominated by large defects (more pixels)."""
    masks, maps = _pixel_inputs(masks, anomaly_maps)
    return float(roc_auc_score(masks.ravel(), maps.ravel()))


def aupro(masks, anomaly_maps, fpr_limit: float = 0.3, num_thresholds: int = 200) -> float:
    """Area under the per-region-overlap curve up to ``fpr_limit``, normalized to [0, 1].

    Every connected defect region counts once, whatever its size, so a missed small scratch
    hurts as much as a missed large crack. FPR is measured on all normal pixels. The curve is
    sampled at ``num_thresholds`` points and integrated with the trapezoid rule.
    """
    if not 0 < fpr_limit < 1:
        raise ValueError("fpr_limit must be in (0, 1)")
    masks, maps = _pixel_inputs(masks, anomaly_maps)

    normal = np.sort(maps[~masks])
    regions = []
    for mask, amap in zip(masks, maps):
        labeled, n = ndimage.label(mask)  # 4-connectivity
        regions.extend(np.sort(amap[labeled == r]) for r in range(1, n + 1))

    # Thresholds: dense where FPR is in [0, fpr_limit], plus an even sweep of the whole range
    # so jumps outside the normal-score range are not skipped. Sorted high -> low.
    fpr_grid = np.linspace(0.0, fpr_limit, num_thresholds)
    thresholds = np.concatenate([
        [np.inf], np.quantile(normal, 1.0 - fpr_grid),
        np.linspace(maps.max(), maps.min(), num_thresholds), [-np.inf],
    ])
    thresholds = np.unique(thresholds)[::-1]

    def above(sorted_scores: np.ndarray) -> np.ndarray:
        """Fraction of scores >= each threshold."""
        return 1.0 - np.searchsorted(sorted_scores, thresholds, side="left") / len(sorted_scores)

    fpr = above(normal)
    pro = np.mean([above(r) for r in regions], axis=0)

    # Keep the curve up to fpr_limit and close it with an interpolated point at fpr_limit.
    k = int(np.searchsorted(fpr, fpr_limit, side="right"))  # fpr is non-decreasing
    f0, f1, p0, p1 = fpr[k - 1], fpr[k], pro[k - 1], pro[k]
    pro_at_limit = p0 + (p1 - p0) * (fpr_limit - f0) / (f1 - f0)
    x = np.append(fpr[:k], fpr_limit)
    y = np.append(pro[:k], pro_at_limit)
    area = np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0)
    return float(area / fpr_limit)


# ---------------------------------------------------------------- one call for result tables

def evaluate(labels, scores, masks=None, anomaly_maps=None, threshold: float | None = None) -> dict:
    """All metrics in one dict. Pixel metrics only if masks and maps are given."""
    out = {"image_auroc": image_auroc(labels, scores)}
    out["best_f1"], out["best_f1_threshold"] = best_f1(labels, scores)
    if threshold is not None:
        out["f1"] = f1_at_threshold(labels, scores, threshold)
        out["threshold"] = float(threshold)
    if masks is not None and anomaly_maps is not None:
        out["pixel_auroc"] = pixel_auroc(masks, anomaly_maps)
        out["aupro"] = aupro(masks, anomaly_maps)
    return out
