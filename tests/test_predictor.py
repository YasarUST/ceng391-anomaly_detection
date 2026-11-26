import numpy as np
import pytest

from industrial_ad.common.predictor import Predictor, check_image, resize_map


class ConstantPredictor(Predictor):
    """Fixed score and a tiny 4 x 4 map, to test the shared logic in isolation."""

    def __init__(self, score: float, threshold: float | None = None) -> None:
        super().__init__(threshold)
        self.score = score

    def _score_and_map(self, img):
        return self.score, np.arange(16, dtype=np.float64).reshape(4, 4)


def _img(h=50, w=30):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_predict_output_format():
    out = ConstantPredictor(0.7, threshold=0.5).predict(_img(50, 30))
    assert set(out) == {"score", "anomaly_map", "label"}
    assert isinstance(out["score"], float)
    assert out["anomaly_map"].shape == (50, 30)  # resized to the input size
    assert out["anomaly_map"].dtype == np.float32


@pytest.mark.parametrize("score, label", [(0.49, "OK"), (0.5, "NG"), (0.9, "NG")])
def test_label_is_ng_when_score_reaches_threshold(score, label):
    # Same rule as eval.metrics: anomalous when score >= threshold.
    assert ConstantPredictor(score, threshold=0.5).predict(_img())["label"] == label


def test_predict_requires_threshold_but_score_and_map_does_not():
    p = ConstantPredictor(0.7)
    with pytest.raises(ValueError):
        p.predict(_img())
    score, amap = p.score_and_map(_img(20, 10))
    assert score == 0.7 and amap.shape == (20, 10)


@pytest.mark.parametrize("bad", [
    np.zeros((10, 10), dtype=np.uint8),        # grayscale
    np.zeros((10, 10, 4), dtype=np.uint8),     # RGBA
    np.zeros((10, 10, 3), dtype=np.float32),   # not uint8
    [[0, 0, 0]],                               # not an array
])
def test_check_image_rejects_bad_input(bad):
    with pytest.raises((TypeError, ValueError)):
        check_image(bad)


def test_resize_map_keeps_values_in_range():
    small = np.array([[0.0, 1.0], [2.0, 3.0]])
    big = resize_map(small, (100, 60))
    assert big.shape == (100, 60) and big.dtype == np.float32
    assert big.min() >= 0.0 and big.max() <= 3.0
