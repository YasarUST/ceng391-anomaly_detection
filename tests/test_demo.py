import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
from PIL import Image

from industrial_ad.app.demo import Demo, example_images, find_runs, overlay
from industrial_ad.data.splits import build_mvtec_split, save_split
from industrial_ad.supervised.resnet import build_resnet50
from industrial_ad.supervised.train import TrainConfig


@pytest.fixture
def roots(tmp_path):
    """metal_nut: checkpoint + results; screw: results only (no checkpoint -> not served)."""
    ckpt_root, results_root = tmp_path / "ckpt", tmp_path / "out"
    torch.manual_seed(0)
    cfg = TrainConfig(category="metal_nut", data_root="d", out_root="o", image_size=64)
    ckpt = ckpt_root / "resnet50" / "metal_nut" / "seed42" / "final.pt"
    ckpt.parent.mkdir(parents=True)
    torch.save({"model_state": build_resnet50(pretrained=False).state_dict(), "epoch": 1,
                "config": asdict(cfg)}, ckpt)

    metrics = {"threshold": 0.5, "image_auroc": 0.9, "f1": 0.8, "n_test": 10,
               "n_test_defective": 4}
    for cat in ("metal_nut", "screw"):
        run = results_root / "resnet50" / cat / "seed42"
        run.mkdir(parents=True)
        (run / "metrics.json").write_text(json.dumps(metrics))
    maps = np.linspace(0, 2, 2 * 8 * 8).reshape(2, 8, 8).astype(np.float16)
    np.savez_compressed(results_root / "resnet50" / "metal_nut" / "seed42" / "predictions.npz",
                        maps=maps, paths=np.array(["a", "b"], dtype=object))
    return ckpt_root, results_root


def test_find_runs_needs_checkpoint_and_metrics(roots):
    runs = find_runs(*roots)
    assert set(runs) == {"metal_nut"}
    run = runs["metal_nut"]
    assert run.threshold == 0.5
    assert 1.9 < run.display_max <= 2.0  # 99.5th percentile of maps in [0, 2]
    assert find_runs(*roots, seed=43) == {}


def test_overlay_keeps_cold_pixels_and_colours_hot_ones():
    img = np.full((20, 30, 3), 100, dtype=np.uint8)
    out = overlay(img, np.zeros((20, 30), dtype=np.float32), vmax=1.0)
    assert out.shape == img.shape and out.dtype == np.uint8
    np.testing.assert_array_equal(out, img)  # zero map leaves the image unchanged

    hot = np.zeros((20, 30), dtype=np.float32)
    hot[:5, :5] = 1.0
    out = overlay(img, hot, vmax=1.0)
    assert out[0, 0, 0] > 100  # red channel up where the map is hot
    np.testing.assert_array_equal(out[10:, 10:], img[10:, 10:])


def test_demo_inspect(roots):
    demo = Demo(find_runs(*roots), device="cpu")
    img = np.random.default_rng(0).integers(0, 256, size=(50, 40, 3), dtype=np.uint8)
    verdict, heat = demo.inspect("metal_nut", img)
    assert verdict.startswith(("## OK", "## NG")) and "threshold 0.5" in verdict
    assert heat.shape == img.shape and heat.dtype == np.uint8
    assert demo.inspect("metal_nut", None) == ("Upload an image first.", None)
    assert "AUROC **0.900**" in demo.describe("metal_nut")
    assert demo.predictor("metal_nut") is demo.predictor("metal_nut")  # loaded once


def test_example_images_one_normal_then_defect_types(tmp_path):
    root = tmp_path / "mvtec"
    cat = root / "metal_nut"

    def save(path, arr):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(path)

    img, mask = np.zeros((8, 8, 3), dtype=np.uint8), np.full((8, 8), 255, dtype=np.uint8)
    for i in range(10):
        save(cat / "train" / "good" / f"{i:03d}.png", img)
    for i in range(4):
        save(cat / "test" / "good" / f"{i:03d}.png", img)
    for defect in ("bent", "scratch"):
        for i in range(2):
            save(cat / "test" / defect / f"{i:03d}.png", img)
            save(cat / "ground_truth" / defect / f"{i:03d}_mask.png", mask)
    splits = tmp_path / "splits"
    save_split(build_mvtec_split(root, "metal_nut", seed=42), splits / "metal_nut.csv")

    examples = example_images(root, ["metal_nut", "screw"], splits)  # screw has no CSV
    assert [c for c, _ in examples] == ["metal_nut"] * 3
    kinds = [p.replace("\\", "/").split("/")[-2] for _, p in examples]
    assert kinds == ["good", "bent", "scratch"]


def test_build_app(roots):
    pytest.importorskip("gradio")
    from industrial_ad.app.demo import build_app

    app = build_app(Demo(find_runs(*roots), device="cpu"))
    assert app is not None
