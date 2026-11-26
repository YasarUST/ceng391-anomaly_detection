"""Folder "views" that expose one split CSV to Anomalib's ``Folder`` datamodule.

Anomalib's own MVTec loader uses the whole ``test/`` folder, which also contains the
``sup_train`` images used by the supervised models. To evaluate every model on the same
``test`` split, we build a small folder tree of symlinks from the CSV instead:

    <out_root>/<category>/
        train/good/    split == train
        val/good/      split == val          (normal only, for threshold selection)
        test/good/     split == test, label 0
        test/defect/   split == test, label 1
        masks/defect/  masks of test/defect, same file names

No image is copied; the tree is cheap to rebuild every Colab session.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd

from industrial_ad.data.splits import load_split


def link_name(rel_path: str) -> str:
    """Unique, flat file name: 'metal_nut/test/bent/000.png' -> 'bent_000.png'."""
    p = Path(rel_path)
    return f"{p.parent.name}_{p.name}"


def _place(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def build_folder_view(csv_path: str | Path, data_root: str | Path, out_root: str | Path,
                      copy: bool = False) -> Path:
    """Build the view for one category CSV and return ``<out_root>/<category>``.

    Set ``copy=True`` where symlinks are not allowed (e.g. Windows without developer mode).
    An existing view for the category is rebuilt from scratch.
    """
    df = load_split(csv_path, data_root)
    categories = df["category"].unique()
    if len(categories) != 1:
        raise ValueError(f"{csv_path} should hold one category, found {list(categories)}")

    view = Path(out_root) / categories[0]
    if view.exists():
        shutil.rmtree(view)

    targets = {
        "train": "train/good",
        "val": "val/good",
    }
    for row in df.itertuples(index=False):
        name = link_name(row.path)
        if row.split in targets:
            _place(Path(row.abs_path), view / targets[row.split] / name, copy)
        elif row.split == "test":
            sub = "defect" if row.label == 1 else "good"
            _place(Path(row.abs_path), view / "test" / sub / name, copy)
            if row.label == 1:
                _place(Path(row.abs_mask_path), view / "masks" / "defect" / name, copy)
        # sup_train rows are not used by anomaly models

    return view


def count_view(view: str | Path) -> pd.Series:
    """File counts per sub-folder, to compare against ``summarize()`` of the CSV."""
    view = Path(view)
    subs = ["train/good", "val/good", "test/good", "test/defect", "masks/defect"]
    return pd.Series({s: len(list((view / s).glob("*"))) for s in subs})
