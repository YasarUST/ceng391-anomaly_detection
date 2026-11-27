import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from industrial_ad.common.evaluation import (
    evaluate_split,
    load_mask,
    per_defect_type,
    save_evaluation,
)
from industrial_ad.common.predictor import Predictor
from industrial_ad.data.splits import build_mvtec_split, save_split


class BrightnessPredictor(Predictor):
    """score = mean brightness, map = brightness: defects are drawn as bright squares."""

    def _score_and_map(self, img):
        gray = img.mean(axis=2) / 255.0
        return float(gray.mean()), gray


@pytest.fixture
def fake_csv(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "mvtec"
    cat = root / "metal_nut"
    rng = np.random.default_rng(0)

    def save(path, arr):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(path)

    def normal():
        return rng.integers(0, 40, size=(64, 64, 3), dtype=np.uint8)

    for i in range(20):
        save(cat / "train" / "good" / f"{i:03d}.png", normal())
    for i in range(5):
        save(cat / "test" / "good" / f"{i:03d}.png", normal())
    for defect in ("scratch", "bent"):
        for i in range(4):
            img, mask = normal(), np.zeros((64, 64), dtype=np.uint8)
            img[16:40, 16:40] = 255
            mask[16:40, 16:40] = 255
            save(cat / "test" / defect / f"{i:03d}.png", img)
            save(cat / "ground_truth" / defect / f"{i:03d}_mask.png", mask)
    csv = tmp_path / "metal_nut.csv"
    save_split(build_mvtec_split(root, "metal_nut", seed=42), csv)
    return csv, root


def test_load_mask_binary_and_empty():
    assert load_mask("", 8).sum() == 0


def test_evaluate_split_protocol(fake_csv, tmp_path):
    csv, root = fake_csv
    p = BrightnessPredictor()
    result = evaluate_split(p, csv, root, eval_size=32, batch_size=4)

    # 4 test/good (floor(5 * 0.3) = 1 moved to sup_train) + 2 defect types x 2 test images each.
    assert result["n_test"] == 8 and result["n_test_defective"] == 4 and result["n_val"] == 2
    assert p.threshold == result["threshold"]  # threshold set from val, ready for predict()
    for key in ("image_auroc", "best_f1", "f1", "pixel_auroc", "aupro"):
        assert 0.0 <= result[key] <= 1.0
    assert result["image_auroc"] == 1.0  # bright defects are trivially separable
    a = result["arrays"]
    assert a["maps"].shape == (8, 32, 32)
    assert list(a["paths"]) == sorted(a["paths"])  # same order as run_anomaly.py

    out = save_evaluation(result, tmp_path / "out", {"model": "brightness"})
    summary = json.loads((out / "metrics.json").read_text())
    assert summary["model"] == "brightness" and "arrays" not in summary
    npz = np.load(out / "predictions.npz", allow_pickle=True)
    assert {"paths", "labels", "scores", "maps", "val_scores"} <= set(npz.files)

    rates = per_defect_type(result)
    assert set(rates.index) == {"good", "scratch", "bent"}
