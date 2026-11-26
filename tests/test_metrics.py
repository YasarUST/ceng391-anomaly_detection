import numpy as np
import pytest

from industrial_ad.eval.metrics import (aupro, best_f1, evaluate, f1_at_threshold, image_auroc,
                                        pixel_auroc, threshold_from_normal)


def _masks_with_squares(n=8, size=64, seed=0):
    """Half the images get one 10x10 defect, the other half stay normal."""
    rng = np.random.default_rng(seed)
    masks = np.zeros((n, size, size), dtype=np.uint8)
    for m in masks[: n // 2]:
        y, x = rng.integers(0, size - 12, 2)
        m[y:y + 10, x:x + 10] = 1
    return masks


def test_image_auroc_perfect_and_reversed():
    labels = [0, 0, 1, 1]
    assert image_auroc(labels, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert image_auroc(labels, [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_image_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        image_auroc([0, 0, 0], [0.1, 0.2, 0.3])


def test_f1_threshold_rules():
    labels = [0, 0, 0, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.7, 0.9]
    f1, thr = best_f1(labels, scores)
    assert f1 == 1.0
    assert f1_at_threshold(labels, scores, thr) == 1.0  # same >= rule as best_f1
    assert threshold_from_normal([0.1, 0.2, 0.3], quantile=1.0) == 0.3


def test_pixel_metrics_perfect_map():
    masks = _masks_with_squares()
    maps = masks.astype(float)
    assert pixel_auroc(masks, maps) == 1.0
    assert aupro(masks, maps) == pytest.approx(1.0)


def test_aupro_reversed_map_is_zero():
    masks = _masks_with_squares()
    assert aupro(masks, 1.0 - masks) == pytest.approx(0.0, abs=1e-6)


def test_aupro_random_map_is_chance():
    # Random scores: PRO ~= FPR, so the normalized area up to FPR 0.3 is ~0.15.
    masks = _masks_with_squares(n=16, size=128)
    maps = np.random.default_rng(1).random(masks.shape)
    assert aupro(masks, maps) == pytest.approx(0.15, abs=0.02)


def test_aupro_counts_each_region_equally():
    # One large defect found, one small defect missed (scored like background noise).
    # Pixel AUROC barely notices; AUPRO = mean(large: 1.0, small: chance 0.15) = 0.575.
    masks = np.zeros((1, 200, 200), dtype=np.uint8)
    masks[0, 10:110, 10:110] = 1  # large: 10000 px
    masks[0, 150:153, 150:153] = 1  # small: 9 px
    maps = np.random.default_rng(2).random(masks.shape) * 0.1  # background noise
    maps[0, 10:110, 10:110] = 1.0
    assert pixel_auroc(masks, maps) > 0.99
    assert aupro(masks, maps) == pytest.approx(0.575, abs=0.05)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        pixel_auroc(np.zeros((1, 4, 4)), np.zeros((1, 4, 5)))


def test_evaluate_keys():
    masks = _masks_with_squares()
    labels = masks.reshape(len(masks), -1).max(axis=1)
    out = evaluate(labels, labels.astype(float), masks, masks.astype(float), threshold=0.5)
    assert set(out) == {"image_auroc", "best_f1", "best_f1_threshold", "f1", "threshold",
                        "pixel_auroc", "aupro"}
