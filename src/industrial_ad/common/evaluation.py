"""Evaluate any Predictor on a split CSV with the shared protocol.

Same protocol as ``scripts/run_anomaly.py`` (PatchCore / PaDiM), so supervised and anomaly
results are directly comparable:
- threshold = ``threshold_from_normal`` on the ``val`` (normal-only) scores,
- metrics from ``industrial_ad.eval.metrics.evaluate`` on the ``test`` split,
- maps and masks compared at ``eval_size x eval_size`` (masks: nearest, maps: bilinear),
- test rows sorted by path,
- output files ``metrics.json`` + ``predictions.npz`` with the same keys.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from industrial_ad.common.predictor import Predictor
from industrial_ad.data.splits import load_split
from industrial_ad.eval.metrics import evaluate, threshold_from_normal


def load_image(path: str | Path) -> np.ndarray:
    """RGB uint8 H x W x 3 (grayscale images are expanded to 3 channels)."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def load_mask(path: str, size: int) -> np.ndarray:
    """Binary uint8 mask at ``size x size``; empty path (normal image) -> all zeros."""
    if not path:
        return np.zeros((size, size), dtype=np.uint8)
    # PIL instead of cv2.imread: cv2 cannot open paths with non-ASCII characters on Windows
    # (e.g. a user folder named "İbrahim") and silently returns None.
    with Image.open(path) as img:
        mask = np.array(img.convert("L"))
    # Nearest neighbour keeps the mask binary (bilinear would create in-between values).
    return (cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def score_paths(predictor: Predictor, paths: list[str], batch_size: int = 16,
                out_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Run ``predict_batch`` over image files in chunks (keeps memory flat)."""
    scores, maps = [], []
    for i in range(0, len(paths), batch_size):
        imgs = [load_image(p) for p in paths[i:i + batch_size]]
        s, m = predictor.predict_batch(imgs, out_size=out_size)
        scores.append(s)
        maps.append(m)
    return np.concatenate(scores), np.concatenate(maps)


def evaluate_split(predictor: Predictor, csv_path: str | Path, data_root: str | Path,
                   eval_size: int = 256, batch_size: int = 16) -> dict:
    """Threshold on ``val``, evaluate on ``test``. Also sets ``predictor.threshold``.

    Returns a dict with the metrics (image_auroc, best_f1, f1, threshold, pixel_auroc, aupro),
    counts, timing, and the raw arrays under ``"arrays"`` for ``save_evaluation``.
    """
    df = load_split(csv_path, data_root)

    val_paths = sorted(df.loc[df["split"] == "val", "abs_path"])
    val_scores, _ = score_paths(predictor, val_paths, batch_size, out_size=eval_size)
    threshold = threshold_from_normal(val_scores)
    predictor.threshold = threshold

    test = df[df["split"] == "test"].sort_values("path").reset_index(drop=True)
    t0 = time.time()
    scores, maps = score_paths(predictor, list(test["abs_path"]), batch_size, out_size=eval_size)
    predict_seconds = time.time() - t0
    labels = test["label"].to_numpy()
    masks = np.stack([load_mask(m, eval_size) for m in test["abs_mask_path"]])

    metrics = evaluate(labels, scores, masks, maps, threshold=threshold)
    return {
        "n_test": len(test),
        "n_test_defective": int(labels.sum()),
        "n_val": len(val_scores),
        "eval_size": eval_size,
        "predict_seconds": round(predict_seconds, 1),
        # Metrics rounded for readability; thresholds kept exact because supervised scores
        # (probabilities) can be tiny, e.g. 2e-5 would round to 0.0 and flag every image NG.
        **{k: v if "threshold" in k else round(v, 4) for k, v in metrics.items()},
        "arrays": {"paths": test["path"].to_numpy(), "labels": labels, "scores": scores,
                   "maps": maps, "val_scores": val_scores,
                   "defect_types": test["defect_type"].to_numpy()},
    }


def save_evaluation(result: dict, out_dir: str | Path, extra: dict | None = None) -> Path:
    """Write ``metrics.json`` (summary + ``extra``) and ``predictions.npz`` to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = result["arrays"]
    summary = {**(extra or {}), **{k: v for k, v in result.items() if k != "arrays"}}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out_dir / "predictions.npz",
                        **{**arrays, "maps": arrays["maps"].astype(np.float16)})
    return out_dir


def per_defect_type(result: dict) -> pd.DataFrame:
    """Share of each test defect type flagged NG at the val threshold (recall per type)."""
    a = result["arrays"]
    df = pd.DataFrame({"defect_type": a["defect_types"], "score": a["scores"]})
    df["flagged_ng"] = df["score"] >= result["threshold"]
    return df.groupby("defect_type")["flagged_ng"].agg(["count", "mean"]).rename(
        columns={"mean": "flagged_ng_rate"})
