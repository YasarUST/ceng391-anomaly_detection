"""Train the ResNet-50 defect classifier on one category.

Example (Colab):

    python -m industrial_ad.supervised.train --category metal_nut \
        --data_root /content/data/mvtec \
        --out_root /content/drive/MyDrive/391/checkpoints

Writes to ``<out_root>/resnet50/<category>/seed<N>/``:
    final.pt      weights after the last epoch  <- the model used for predict / eval
    best.pt       weights of the epoch with the lowest validation loss (comparison only)
    config.json   every setting used for the run
    history.json  per-epoch train loss / val loss / val AUROC

Why the last epoch and not the "best" one: the validation set is tiny (e.g. metal_nut: 22
normal + 8 defective), so val AUROC saturates at 1.0 and val loss jumps from epoch to epoch;
picking the extreme of such a noisy curve mostly picks noise. Training for a fixed number of
epochs with a cosine schedule and keeping the final weights is the more reliable choice here.
Validation is still logged every epoch to check that training behaves.

Training data   : ``train`` (normal) + ``sup_train`` minus its held-out 20 % (defective).
Validation data : ``val`` (normal) + ``sup_val`` (the held-out 20 % of ``sup_train``).
The ``test`` split is never touched here; final metrics come from the eval module.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from industrial_ad.data.splits import load_split
from industrial_ad.supervised.dataset import (
    DefectClassificationDataset,
    build_transforms,
    split_sup_train,
)
from industrial_ad.supervised.resnet import NUM_CLASSES, build_resnet50

MODEL_NAME = "resnet50"
FINAL_CKPT = "final.pt"


@dataclass
class TrainConfig:
    category: str
    data_root: str
    out_root: str
    split_csv: str | None = None  # default: data/splits/mvtec/<category>.csv
    seed: int = 42
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    image_size: int = 224
    sup_val_ratio: float = 0.2
    num_workers: int = 2
    pretrained: bool = True

    @property
    def run_dir(self) -> Path:
        return Path(self.out_root) / MODEL_NAME / self.category / f"seed{self.seed}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(labels: list[int]) -> torch.Tensor:
    """Inverse-frequency weights, w_c = N / (2 * n_c), so both classes count equally in the loss.

    This is the *only* imbalance fix: no WeightedRandomSampler on top, or the minority class
    would be up-weighted twice.
    """
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    if (counts == 0).any():
        raise ValueError(f"training set is missing a class: counts={counts.tolist()}")
    return torch.tensor(len(labels) / (NUM_CLASSES * counts), dtype=torch.float32)


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None) -> tuple[float, np.ndarray,
                                                                         np.ndarray]:
    """One pass over ``loader``. Trains if ``optimizer`` is given, otherwise only evaluates.

    Returns (mean loss, P(NG) per image, true labels).
    """
    train = optimizer is not None
    model.train(train)
    total_loss, scores, targets = 0.0, [], []

    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            scores.append(torch.softmax(logits, dim=1)[:, 1].detach().cpu())
            targets.append(labels.cpu())

    return (total_loss / len(loader.dataset), torch.cat(scores).numpy(),
            torch.cat(targets).numpy())


def train(cfg: TrainConfig) -> dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    csv = cfg.split_csv or f"data/splits/mvtec/{cfg.category}.csv"
    df = split_sup_train(load_split(csv), val_ratio=cfg.sup_val_ratio, seed=cfg.seed)

    train_ds = DefectClassificationDataset(df, cfg.data_root, ("train", "sup_train"),
                                           build_transforms(True, cfg.image_size))
    val_ds = DefectClassificationDataset(df, cfg.data_root, ("val", "sup_val"),
                                         build_transforms(False, cfg.image_size))

    # Seeded generator -> same shuffling order on every run with the same seed.
    g = torch.Generator().manual_seed(cfg.seed)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, generator=g,
                              num_workers=cfg.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=pin)

    model = build_resnet50(cfg.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_ds.labels).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # Cosine decay: big steps early, small steps at the end for a stable final model.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"device={device}  train={len(train_ds)} (NG={sum(train_ds.labels)})  "
          f"val={len(val_ds)} (NG={sum(val_ds.labels)})  -> {run_dir}")

    history, best_loss, best_epoch = [], float("inf"), 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_scores, val_targets = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        # Logged for monitoring only. With few defective val images AUROC saturates
        # (one mis-ordered pair = a big jump), so it is not used to pick the checkpoint.
        val_auroc = float(roc_auc_score(val_targets, val_scores))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_auroc": val_auroc})
        print(f"epoch {epoch:3d}/{cfg.epochs}  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  val_auroc={val_auroc:.4f}  ({time.time() - t0:.0f}s)")

        # best.pt is kept for comparison only; the small val set makes it noisy (see docstring).
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            _save(model, cfg, history[-1], run_dir / "best.pt")

        (run_dir / "history.json").write_text(json.dumps(history, indent=2))

    # The model actually used downstream: weights after the last epoch, when the cosine
    # schedule has brought the learning rate to ~0 and training has settled.
    _save(model, cfg, history[-1], run_dir / FINAL_CKPT)
    print(f"final model (epoch {cfg.epochs}) saved to {run_dir / FINAL_CKPT}  "
          f"[lowest val_loss was epoch {best_epoch}: {best_loss:.4f}, kept as best.pt]")
    return {"final_ckpt": str(run_dir / FINAL_CKPT), "best_epoch": best_epoch,
            "best_val_loss": best_loss, "run_dir": str(run_dir), "history": history}


def _save(model: nn.Module, cfg: TrainConfig, metrics: dict, path: Path) -> None:
    torch.save({"model_state": model.state_dict(), **metrics, "config": asdict(cfg)}, path)


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--category", required=True)
    p.add_argument("--data_root", required=True, help="folder that contains <category>/")
    p.add_argument("--out_root", required=True, help="checkpoint root, e.g. .../391/checkpoints")
    p.add_argument("--split_csv", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--no_pretrained", dest="pretrained", action="store_false")
    return TrainConfig(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
