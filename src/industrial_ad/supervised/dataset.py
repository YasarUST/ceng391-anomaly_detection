"""Image-level defect classification dataset (OK=0 / NG=1) built on the shared split CSVs.

Which splits a dataset uses is decided by the caller, not hard-coded here, e.g.

    df = load_split("data/splits/mvtec/metal_nut.csv", data_root)
    df = split_sup_train(df, val_ratio=0.2, seed=42)
    train_ds = DefectClassificationDataset(df, data_root, ("train", "sup_train"),
                                           build_transforms(train=True))
    val_ds = DefectClassificationDataset(df, data_root, ("val", "sup_val"),
                                         build_transforms(train=False))
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from industrial_ad.data.splits import SPLITS, load_split

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Extra split name produced by split_sup_train(): the held-out part of sup_train.
SUP_VAL = "sup_val"
KNOWN_SPLITS = (*SPLITS, SUP_VAL)


def split_sup_train(df: pd.DataFrame, val_ratio: float = 0.2,
                    seed: int = 42) -> pd.DataFrame:
    """Move ``val_ratio`` of ``sup_train`` (stratified by defect type) into a ``sup_val`` split.

    The official ``val`` split has normal images only, so a supervised model cannot be
    validated on it alone. Returns a copy of ``df`` with those rows relabelled; ``test``
    and every other split are untouched. Callers then pick rows via the dataset's ``splits``.
    """
    out = df.copy()
    for defect_type in sorted(out.loc[out["split"] == "sup_train", "defect_type"].unique()):
        idx = out.index[(out["split"] == "sup_train") & (out["defect_type"] == defect_type)]
        idx = np.asarray(sorted(idx))
        # Keep at least one image per type on each side when the type has >= 2 images.
        n_val = round(len(idx) * val_ratio)
        if len(idx) >= 2:
            n_val = min(max(n_val, 1), len(idx) - 1)
        # Per-type RNG stream (same idea as data/splits.py): stable across runs and
        # independent of which other defect types exist.
        rng = np.random.default_rng([seed, zlib.crc32(defect_type.encode())])
        val_idx = rng.permutation(idx)[:n_val]
        out.loc[val_idx, "split"] = SUP_VAL
    return out


class DefectClassificationDataset(Dataset):
    """Returns ``(image_tensor, label)`` with label 0 = OK, 1 = NG (``torch.long``)."""

    def __init__(
        self,
        split_df: pd.DataFrame | str | Path,
        data_root: str | Path,
        splits: Sequence[str],
        transform: Callable | None = None,
    ) -> None:
        if isinstance(splits, str):  # ("train") is a str, not a tuple -> easy mistake
            splits = (splits,)
        unknown = set(splits) - set(KNOWN_SPLITS)
        if unknown:
            raise ValueError(f"unknown split names {sorted(unknown)}; expected {KNOWN_SPLITS}")

        root = Path(data_root)
        if isinstance(split_df, (str, Path)):
            df = load_split(split_df, root)
        else:
            df = split_df.copy()
            df["abs_path"] = [str(root / p) for p in df["path"]]

        # reset_index so position i in the dataset is row i of the frame.
        self.df = df[df["split"].isin(splits)].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"no rows for splits {tuple(splits)}")

        self.splits = tuple(splits)
        self.transform = transform if transform is not None else build_transforms(train=False)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        # PIL gives RGB (cv2 would give BGR); convert also turns grayscale categories
        # (screw, ...) into 3 channels, which the ImageNet-pretrained ResNet expects.
        with Image.open(row["abs_path"]) as img:
            image = img.convert("RGB")
        return self.transform(image), torch.tensor(int(row["label"]), dtype=torch.long)

    @property
    def labels(self) -> list[int]:
        """Labels without opening any image (for WeightedRandomSampler / class weights)."""
        return self.df["label"].astype(int).tolist()


def build_transforms(train: bool, image_size: int = 224) -> Callable:
    """ImageNet-normalized transforms; light, label-safe augmentation for training only.

    No flips and no large rotations/shifts: ``metal_nut`` has a ``flip`` defect type and
    ``transistor`` a ``misplaced`` one, so those augmentations would turn OK images into NG.
    """
    steps: list[Callable] = [T.Resize((image_size, image_size))]
    if train:
        steps += [
            T.RandomRotation(degrees=5),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    steps += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(steps)
