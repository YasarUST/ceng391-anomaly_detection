"""Four-panel heat map figures: image | ground truth | anomaly map | overlay.

Example (Colab, after run_anomaly.py):
    python scripts/make_panels.py --model patchcore --data_root /content/data/mvtec \
        --categories metal_nut screw tile

Reads ``<runs_dir>/<model>/<category>/seed<N>/predictions.npz``. For each category it shows the
highest-scoring defect (a success case), the lowest-scoring defect (the hardest one for the
model) and, with ``--with_normal``, the highest-scoring normal image (closest to a false alarm).
The threshold in the titles is recomputed from the saved val scores, as in run_anomaly.py.
Colors are scaled per category, so maps of one figure are comparable with each other.

Writes ``results/figures/panels_<model>_<category>.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from industrial_ad.data.splits import load_split  # noqa: E402
from industrial_ad.eval.metrics import threshold_from_normal  # noqa: E402


def load_rgb(path: str, size: int) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (size, size),
                      interpolation=cv2.INTER_AREA)


def load_mask(path: str, size: int) -> np.ndarray:
    if not path:
        return np.zeros((size, size), dtype=np.uint8)
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return (cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def pick_rows(labels: np.ndarray, scores: np.ndarray, with_normal: bool) -> list[tuple[int, str]]:
    defect = np.flatnonzero(labels == 1)
    rows = [(int(defect[np.argmax(scores[defect])]), "highest-scoring defect"),
            (int(defect[np.argmin(scores[defect])]), "lowest-scoring defect")]
    if with_normal:
        normal = np.flatnonzero(labels == 0)
        rows.append((int(normal[np.argmax(scores[normal])]), "highest-scoring normal"))
    return rows


def make_figure(category: str, model: str, pred: dict, df, out_png: Path,
                with_normal: bool) -> None:
    paths, labels, scores, maps = pred["paths"], pred["labels"], pred["scores"], pred["maps"]
    maps = maps.astype(np.float32)
    size = maps.shape[-1]
    threshold = threshold_from_normal(pred["val_scores"])
    vmin, vmax = np.percentile(maps, [1, 99.9])
    rows = df.set_index("path")

    picks = pick_rows(labels, scores, with_normal)
    fig, axes = plt.subplots(len(picks), 4, figsize=(12, 3.2 * len(picks)), squeeze=False)
    for (i, why), ax in zip(picks, axes):
        row = rows.loc[paths[i]]
        img = load_rgb(row["abs_path"], size)
        gt = load_mask(row["abs_mask_path"], size)
        amap = np.clip((maps[i] - vmin) / (vmax - vmin), 0, 1)
        heat = plt.get_cmap("jet")(amap)[..., :3]
        overlay = 0.55 * img / 255.0 + 0.45 * heat

        verdict = "flagged" if scores[i] >= threshold else "missed" if labels[i] else "passed"
        ax[0].imshow(img)
        ax[0].set_title(f"{why}\n{row['defect_type']}", fontsize=9)
        ax[1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        ax[1].set_title("ground truth", fontsize=9)
        ax[2].imshow(amap, cmap="jet", vmin=0, vmax=1)
        ax[2].set_title(f"anomaly map\nscore {scores[i]:.1f} / thr {threshold:.1f} -> {verdict}",
                        fontsize=9)
        ax[3].imshow(overlay)
        if gt.any():
            ax[3].contour(gt, levels=[0.5], colors="lime", linewidths=1)
        ax[3].set_title("overlay (green: ground truth)", fontsize=9)
        for a in ax:
            a.axis("off")

    fig.suptitle(f"{model} - {category}", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--categories", nargs="+", required=True)
    p.add_argument("--runs_dir", default="/content/runs")
    p.add_argument("--splits_dir", default="data/splits/mvtec")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--with_normal", action="store_true")
    p.add_argument("--results_dir", default="results")
    args = p.parse_args()

    for cat in args.categories:
        npz = Path(args.runs_dir) / args.model / cat / f"seed{args.seed}" / "predictions.npz"
        pred = dict(np.load(npz, allow_pickle=True))
        df = load_split(Path(args.splits_dir) / f"{cat}.csv", args.data_root)
        out = Path(args.results_dir) / "figures" / f"panels_{args.model}_{cat}.png"
        make_figure(cat, args.model, pred, df, out, args.with_normal)
        print("saved", out)


if __name__ == "__main__":
    main()
