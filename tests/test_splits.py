from pathlib import Path

import pandas as pd
import pytest

from industrial_ad.data.splits import build_mvtec_split, check_split, load_split, save_split


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> Path:
    """Tiny MVTec-like tree: 20 train/good, 6 test/good, 2 defect types (7 and 4 images)."""
    cat = tmp_path / "metal_nut"
    for i in range(20):
        _touch(cat / "train" / "good" / f"{i:03d}.png")
    for i in range(6):
        _touch(cat / "test" / "good" / f"{i:03d}.png")
    for defect, n in [("scratch", 7), ("bent", 4)]:
        for i in range(n):
            _touch(cat / "test" / defect / f"{i:03d}.png")
            _touch(cat / "ground_truth" / defect / f"{i:03d}_mask.png")
    return tmp_path


def test_split_follows_protocol(fake_mvtec):
    df = build_mvtec_split(fake_mvtec, "metal_nut", seed=42)
    check_split(df)

    counts = df.groupby("split").size().to_dict()
    assert counts == {"train": 18, "val": 2, "sup_train": 3 + 2, "test": 6 + 4 + 2}

    # Stratified: each defect type appears in both sup_train and test.
    for split in ("sup_train", "test"):
        assert set(df[(df.split == split) & (df.label == 1)].defect_type) == {"scratch", "bent"}

    # Relative POSIX paths only.
    assert not df["path"].str.contains(r"\\").any()
    assert df["path"].str.startswith("metal_nut/").all()


def test_split_is_deterministic(fake_mvtec):
    a = build_mvtec_split(fake_mvtec, "metal_nut", seed=42)
    b = build_mvtec_split(fake_mvtec, "metal_nut", seed=42)
    c = build_mvtec_split(fake_mvtec, "metal_nut", seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert not a["split"].equals(c["split"])


def test_missing_mask_raises(fake_mvtec):
    (fake_mvtec / "metal_nut" / "ground_truth" / "bent" / "000_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="Missing mask"):
        build_mvtec_split(fake_mvtec, "metal_nut")


def test_check_split_catches_leakage(fake_mvtec):
    df = build_mvtec_split(fake_mvtec, "metal_nut")
    leaked = pd.concat([df, df[df.split == "sup_train"].assign(split="test")])
    with pytest.raises(AssertionError, match="leakage"):
        check_split(leaked)


def test_save_and_load_roundtrip(fake_mvtec, tmp_path):
    df = build_mvtec_split(fake_mvtec, "metal_nut")
    out = tmp_path / "splits" / "metal_nut.csv"
    save_split(df, out)
    loaded = load_split(out, data_root=fake_mvtec)
    assert len(loaded) == len(df)
    good = loaded[loaded.label == 0].iloc[0]
    assert good.mask_path == "" and good.abs_mask_path == ""
    assert Path(loaded.iloc[0].abs_path).exists()
