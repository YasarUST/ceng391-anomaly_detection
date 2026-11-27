from dataclasses import asdict

import numpy as np
import pytest
import torch

from industrial_ad.supervised.gradcam import GradCAM
from industrial_ad.supervised.resnet import ResNetPredictor, build_resnet50
from industrial_ad.supervised.train import TrainConfig


@pytest.fixture
def ckpt(tmp_path):
    """Untrained ResNet-50 saved in the same format as train.py writes."""
    torch.manual_seed(0)
    model = build_resnet50(pretrained=False)
    cfg = TrainConfig(category="metal_nut", data_root="d", out_root="o", image_size=64)
    path = tmp_path / "final.pt"
    torch.save({"model_state": model.state_dict(), "epoch": 1, "config": asdict(cfg)}, path)
    return path


def test_gradcam_shape_and_nonnegative():
    model = build_resnet50(pretrained=False).eval()
    cam = GradCAM(model, model.layer4)
    with torch.no_grad():  # Grad-CAM must still work inside no_grad
        logits, maps = cam(torch.randn(2, 3, 64, 64))
    assert logits.shape == (2, 2)
    assert maps.shape == (2, 2, 2)  # 64 / 32 = 2 for ResNet-50 layer4
    assert (maps >= 0).all()
    cam.remove()


def test_resnet_predictor_contract(ckpt):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(90, 70, 3), dtype=np.uint8)  # non-square, not 64
    out = ResNetPredictor(ckpt, threshold=0.5, device="cpu").predict(img)
    assert 0.0 <= out["score"] <= 1.0
    assert out["anomaly_map"].shape == (90, 70)
    assert out["anomaly_map"].dtype == np.float32
    assert out["label"] in ("OK", "NG")


def test_resnet_predictor_does_not_change_weights(ckpt):
    p = ResNetPredictor(ckpt, device="cpu")
    before = {k: v.clone() for k, v in p.model.state_dict().items()}
    p.score_and_map(np.zeros((64, 64, 3), dtype=np.uint8))
    after = p.model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_resnet_batch_equals_single(ckpt):
    p = ResNetPredictor(ckpt, device="cpu")
    rng = np.random.default_rng(1)
    imgs = [rng.integers(0, 256, size=(80, 80, 3), dtype=np.uint8) for _ in range(3)]
    scores, maps = p.predict_batch(imgs)
    for img, s, m in zip(imgs, scores, maps):
        s1, m1 = p.score_and_map(img)
        assert s == pytest.approx(s1, abs=1e-5)
        np.testing.assert_allclose(m, m1, rtol=1e-4, atol=1e-5)
