"""Fixed train/val/sup_train/test splits for MVTec AD.

Split protocol
--------------
- ``train``     : ``train/good`` minus the validation part. Anomaly models train on this only.
- ``val``       : ``val_ratio`` of ``train/good`` (normal images only), used for threshold selection.
- ``sup_train`` : ``sup_ratio`` of the defective test images, stratified by defect type.
                  Supervised models train on this (plus ``train`` normals).
- ``test``      : all ``test/good`` images + the remaining defective images.
                  Every model, supervised or not, is evaluated on this shared set.

Paths in the CSV are POSIX paths relative to the dataset root, so the same CSV works on
Colab, Windows and Linux.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["path", "category", "split", "label", "defect_type", "mask_path"]
SPLITS = ("train", "val", "sup_train", "test")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

MVTEC_FOCUS_CATEGORIES = ["metal_nut", "screw", "tile", "transistor", "cable", "carpet"]


def _list_images(folder: Path) -> list[Path]:
    # Sorted so the result does not depend on the OS / filesystem listing order.
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def _category_rng(seed: int, category: str) -> np.random.Generator:
    # Each category gets its own stream derived from (seed, name), so adding or removing a
    # category never changes the split of another one. crc32 is stable across runs, unlike hash().
    return np.random.default_rng([seed, zlib.crc32(category.encode())])


def _row(root: Path, img: Path, category: str, split: str, label: int, defect_type: str,
         mask: Path | None) -> dict:
    return {
        "path": img.relative_to(root).as_posix(),
        "category": category,
        "split": split,
        "label": label,
        "defect_type": defect_type,
        "mask_path": mask.relative_to(root).as_posix() if mask is not None else "",
    }


def build_mvtec_split(root: str | Path, category: str, seed: int = 42,
                      val_ratio: float = 0.1, sup_ratio: float = 0.5) -> pd.DataFrame:
    """Scan one MVTec AD category folder and return its split as a DataFrame."""
    root = Path(root)
    cat_dir = root / category
    if not (cat_dir / "train" / "good").is_dir():
        raise FileNotFoundError(f"{cat_dir / 'train' / 'good'} not found; is --data_root correct?")

    rng = _category_rng(seed, category)
    rows: list[dict] = []

    # Normal training images -> train / val
    train_good = _list_images(cat_dir / "train" / "good")
    n_val = int(round(len(train_good) * val_ratio))
    val_idx = set(rng.permutation(len(train_good))[:n_val].tolist())
    for i, img in enumerate(train_good):
        rows.append(_row(root, img, category, "val" if i in val_idx else "train", 0, "good", None))

    # Test images
    for type_dir in sorted(p for p in (cat_dir / "test").iterdir() if p.is_dir()):
        defect_type = type_dir.name
        images = _list_images(type_dir)

        if defect_type == "good":
            for img in images:
                rows.append(_row(root, img, category, "test", 0, "good", None))
            continue

        # Stratified by defect type: split each type separately so both halves contain every
        # type. floor() means an odd count leaves the extra image in the shared test set.
        n_sup = int(len(images) * sup_ratio)
        sup_idx = set(rng.permutation(len(images))[:n_sup].tolist())
        for i, img in enumerate(images):
            mask = cat_dir / "ground_truth" / defect_type / f"{img.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(f"Missing mask for {img}: expected {mask}")
            split = "sup_train" if i in sup_idx else "test"
            rows.append(_row(root, img, category, split, 1, defect_type, mask))

    return pd.DataFrame(rows, columns=COLUMNS)


def check_split(df: pd.DataFrame) -> None:
    """Raise AssertionError if the split breaks the protocol (leakage, wrong labels, ...)."""
    assert list(df.columns) == COLUMNS, f"unexpected columns: {list(df.columns)}"
    assert df["path"].is_unique, "an image appears in more than one row (data leakage)"
    assert set(df["split"]) <= set(SPLITS), f"unknown split values: {set(df['split'])}"

    normal_only = df[df["split"].isin(["train", "val"])]
    assert (normal_only["label"] == 0).all(), "train/val must contain normal images only"

    defects = df[df["label"] == 1]
    assert (defects["mask_path"] != "").all(), "every defective image needs a mask"
    assert (df.loc[df["label"] == 0, "mask_path"] == "").all(), "normal images must have no mask"

    test = df[df["split"] == "test"]
    assert (test["label"] == 0).any() and (test["label"] == 1).any(), \
        "test split needs both normal and defective images"


def save_split(df: pd.DataFrame, out_csv: str | Path) -> None:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    # Sorted rows + "\n" line endings: re-running the script gives a byte-identical file,
    # so git shows no diff unless the split really changed.
    df.sort_values("path").to_csv(out_csv, index=False, lineterminator="\n")


def load_split(csv_path: str | Path, data_root: str | Path | None = None) -> pd.DataFrame:
    """Read a split CSV. If ``data_root`` is given, add absolute ``abs_path`` / ``abs_mask_path``."""
    df = pd.read_csv(csv_path, keep_default_na=False)
    if data_root is not None:
        root = Path(data_root)
        df["abs_path"] = [str(root / p) for p in df["path"]]
        df["abs_mask_path"] = [str(root / m) if m else "" for m in df["mask_path"]]
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Image counts per split, normal vs defective."""
    table = pd.crosstab(df["split"], df["label"].map({0: "normal", 1: "defective"}))
    return table.reindex([s for s in SPLITS if s in table.index]).fillna(0).astype(int)
