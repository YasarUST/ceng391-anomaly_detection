import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from industrial_ad.data.splits import build_mvtec_split, save_split
from industrial_ad.supervised.resnet import load_resnet50
from industrial_ad.supervised.train import TrainConfig, class_weights, parse_args, train


def _save_png(path: Path, mode: str = "RGB") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, (32, 32)).save(path)


@pytest.fixture
def fake_run(tmp_path: Path) -> TrainConfig:
    root = tmp_path / "mvtec"
    cat = root / "metal_nut"
    for i in range(10):
        _save_png(cat / "train" / "good" / f"{i:03d}.png")
    for i in range(2):
        _save_png(cat / "test" / "good" / f"{i:03d}.png")
    for defect in ("scratch", "bent"):
        for i in range(6):
            _save_png(cat / "test" / defect / f"{i:03d}.png")
            _save_png(cat / "ground_truth" / defect / f"{i:03d}_mask.png", "L")
    csv = tmp_path / "metal_nut.csv"
    save_split(build_mvtec_split(root, "metal_nut", seed=42), csv)
    return TrainConfig(category="metal_nut", data_root=str(root), out_root=str(tmp_path / "ckpt"),
                       split_csv=str(csv), epochs=1, batch_size=4, image_size=64,
                       num_workers=0, pretrained=False)


def test_class_weights_balance_classes():
    w = class_weights([0, 0, 0, 1])
    # n_0 * w_0 == n_1 * w_1: both classes contribute equally to the loss.
    assert torch.isclose(3 * w[0], 1 * w[1])


def test_class_weights_reject_missing_class():
    with pytest.raises(ValueError):
        class_weights([0, 0, 0])


def test_train_smoke_writes_checkpoint(fake_run):
    result = train(fake_run)
    run_dir = Path(result["run_dir"])
    assert run_dir == Path(fake_run.out_root) / "resnet50" / "metal_nut" / "seed42"
    for name in ("final.pt", "best.pt", "config.json", "history.json"):
        assert (run_dir / name).is_file()
    assert len(json.loads((run_dir / "history.json").read_text())) == 1

    model = load_resnet50(result["final_ckpt"])
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 2)


def test_best_checkpoint_is_lowest_val_loss_epoch(fake_run):
    fake_run.epochs = 3
    result = train(fake_run)
    losses = [h["val_loss"] for h in result["history"]]
    expected = losses.index(min(losses)) + 1  # epochs are 1-based
    ckpt = torch.load(Path(result["run_dir"]) / "best.pt", weights_only=False)
    assert result["best_epoch"] == ckpt["epoch"] == expected
    assert ckpt["val_loss"] == min(losses)


def test_final_checkpoint_is_last_epoch(fake_run):
    fake_run.epochs = 3
    result = train(fake_run)
    ckpt = torch.load(result["final_ckpt"], weights_only=False)
    assert ckpt["epoch"] == 3
    assert ckpt["val_loss"] == result["history"][-1]["val_loss"]


def test_parse_args_defaults():
    cfg = parse_args(["--category", "screw", "--data_root", "d", "--out_root", "o"])
    assert cfg.pretrained and cfg.seed == 42 and cfg.epochs == 30
