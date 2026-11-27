from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from industrial_ad.data.splits import build_mvtec_split
from industrial_ad.supervised.dataset import (
    SUP_VAL,
    DefectClassificationDataset,
    build_transforms,
    split_sup_train,
)


def _save_png(path: Path, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, (32, 32), color=128 if mode == "L" else (128, 64, 32)).save(path)


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> Path:
    """Tiny MVTec-like tree with real (decodable) PNGs; train/good images are grayscale."""
    cat = tmp_path / "metal_nut"
    for i in range(10):
        _save_png(cat / "train" / "good" / f"{i:03d}.png", "L")
    for i in range(4):
        _save_png(cat / "test" / "good" / f"{i:03d}.png", "RGB")
    for defect, n in [("scratch", 10), ("bent", 6)]:
        for i in range(n):
            _save_png(cat / "test" / defect / f"{i:03d}.png", "RGB")
            _save_png(cat / "ground_truth" / defect / f"{i:03d}_mask.png", "L")
    return tmp_path


@pytest.fixture
def split_df(fake_mvtec: Path) -> pd.DataFrame:
    return build_mvtec_split(fake_mvtec, "metal_nut", seed=42)


def test_length_matches_filtered_rows(fake_mvtec, split_df):
    ds = DefectClassificationDataset(split_df, fake_mvtec, ("train", "sup_train"))
    assert len(ds) == split_df["split"].isin(["train", "sup_train"]).sum()


def test_item_shape_dtype_and_label(fake_mvtec, split_df):
    ds = DefectClassificationDataset(split_df, fake_mvtec, ("train", "sup_train", "test"),
                                     build_transforms(train=True))
    for i in range(len(ds)):
        image, label = ds[i]
        assert image.shape == (3, 224, 224)
        assert image.dtype == torch.float32
        assert label.dtype == torch.long
        assert label.item() in (0, 1)
        assert label.item() == ds.labels[i]


def test_grayscale_becomes_three_channels(fake_mvtec, split_df):
    ds = DefectClassificationDataset(split_df, fake_mvtec, ("train",))
    image, _ = ds[0]
    assert image.shape[0] == 3


def test_accepts_csv_path(fake_mvtec, split_df, tmp_path):
    csv = tmp_path / "split.csv"
    split_df.to_csv(csv, index=False)
    ds = DefectClassificationDataset(csv, fake_mvtec, ("test",))
    assert len(ds) == (split_df["split"] == "test").sum()


def test_training_set_has_no_test_rows(fake_mvtec, split_df):
    ds = DefectClassificationDataset(split_df, fake_mvtec, ("train", "sup_train"))
    assert "test" not in set(ds.df["split"])
    test_paths = set(split_df.loc[split_df["split"] == "test", "path"])
    assert test_paths.isdisjoint(ds.df["path"])


def test_unknown_split_raises(fake_mvtec, split_df):
    with pytest.raises(ValueError):
        DefectClassificationDataset(split_df, fake_mvtec, ("trian",))


def test_split_sup_train_is_stratified_and_leak_free(split_df):
    out = split_sup_train(split_df, val_ratio=0.2, seed=42)

    # Only sup_train rows move; test is untouched.
    assert (out.loc[split_df["split"] != "sup_train", "split"]
            == split_df.loc[split_df["split"] != "sup_train", "split"]).all()
    assert (out["split"] == "test").sum() == (split_df["split"] == "test").sum()

    # Every defect type keeps images on both sides. (sup_train also holds test/good normals,
    # so look at defective rows only.)
    for split in ("sup_train", SUP_VAL):
        defects = out[(out["split"] == split) & (out["label"] == 1)]
        assert set(defects["defect_type"]) == {"scratch", "bent"}

    # Training and validation sets built the way train.py builds them share no image,
    # and neither touches test.
    train_paths = set(out.loc[out["split"].isin(["train", "sup_train"]), "path"])
    val_paths = set(out.loc[out["split"].isin(["val", SUP_VAL]), "path"])
    test_paths = set(out.loc[out["split"] == "test", "path"])
    assert train_paths.isdisjoint(val_paths)
    assert test_paths.isdisjoint(train_paths | val_paths)

    # Deterministic for a fixed seed.
    assert out.equals(split_sup_train(split_df, val_ratio=0.2, seed=42))
