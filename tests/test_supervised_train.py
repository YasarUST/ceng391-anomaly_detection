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


def test_final_run_uses_all_sup_train(fake_run):
    # Fake split: train 9 + val 1 normal; sup_train 3 scratch + 3 bent.
    result = train(fake_run)
    run_dir = Path(result["run_dir"])
    assert run_dir == Path(fake_run.out_root) / "resnet50" / "metal_nut" / "seed42"
    assert result["n_train"] == 9 + 6  # every sup_train image is trained on
    assert result["n_val"] == 1        # val = normal images only
    for name in ("final.pt", "config.json", "history.json"):
        assert (run_dir / name).is_file()
    assert not (run_dir / "best.pt").exists()
    history = json.loads((run_dir / "history.json").read_text())
    assert len(history) == 1 and history[0]["val_auroc"] is None  # one class -> undefined

    model, config = load_resnet50(result["final_ckpt"])
    assert config["category"] == "metal_nut"
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 2)


def test_diagnostic_run_holds_out_sup_val_in_separate_folder(fake_run):
    fake_run.sup_val_ratio = 0.2
    fake_run.epochs = 3
    result = train(fake_run)
    assert Path(result["run_dir"]) == (Path(fake_run.out_root) / "resnet50_diag" / "metal_nut"
                                       / "seed42")
    assert result["n_train"] == 9 + 4  # one image per defect type held out
    assert result["n_val"] == 1 + 2
    assert all(h["val_auroc"] is not None for h in result["history"])

    # best.pt = epoch with the lowest val loss.
    losses = [h["val_loss"] for h in result["history"]]
    ckpt = torch.load(Path(result["run_dir"]) / "best.pt", weights_only=False)
    assert result["best_epoch"] == ckpt["epoch"] == losses.index(min(losses)) + 1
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
    assert not cfg.diagnostic
