"""Defect size statistics for MVTec AD: how large is each connected defect region?

Example (Colab, after extracting the dataset):
    python scripts/defect_stats.py --data_root /content/data/mvtec

Uses every defective image of the split CSVs (sup_train + test). Regions are connected
components of the ground-truth mask with the same 4-connectivity as ``metrics.aupro``, so the
"regions" counted here are exactly the units AUPRO averages over. Size is reported as a
percentage of the image area, which does not depend on the image resolution.

Writes:
    results/tables/defect_regions_mvtec.csv   one row per region
    results/tables/defect_size_summary.csv    per-category summary
    results/figures/defect_size_hist.png      histogram (log x axis)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402

from industrial_ad.data.splits import MVTEC_FOCUS_CATEGORIES, load_split  # noqa: E402


def region_rows(df: pd.DataFrame) -> list[dict]:
    rows = []
    for r in df[df["label"] == 1].itertuples(index=False):
        mask = cv2.imread(r.abs_mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(r.abs_mask_path)
        labeled, n = ndimage.label(mask > 0)
        areas = ndimage.sum_labels(np.ones_like(labeled), labeled, index=np.arange(1, n + 1))
        for area in np.atleast_1d(areas):
            rows.append({"category": r.category, "path": r.path, "split": r.split,
                         "defect_type": r.defect_type, "area_px": int(area),
                         "area_pct": 100.0 * float(area) / mask.size})
    return rows


def summarize(regions: pd.DataFrame) -> pd.DataFrame:
    g = regions.groupby("category")
    table = pd.DataFrame({
        "defect_images": g["path"].nunique(),
        "regions": g.size(),
        "median_area_pct": g["area_pct"].median(),
        "p10_area_pct": g["area_pct"].quantile(0.10),
        "p90_area_pct": g["area_pct"].quantile(0.90),
        "share_below_1pct": g["area_pct"].apply(lambda a: (a < 1.0).mean()),
    })
    return table.round(4)


def plot_hist(regions: pd.DataFrame, out_png: Path) -> None:
    bins = np.logspace(np.log10(max(regions["area_pct"].min(), 1e-4)),
                       np.log10(regions["area_pct"].max()), 30)
    fig, ax = plt.subplots(figsize=(7, 4))
    for cat, sub in regions.groupby("category"):
        ax.hist(sub["area_pct"], bins=bins, histtype="step", linewidth=1.6, label=cat)
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("defect region area (% of image, log scale)")
    ax.set_ylabel("number of regions")
    ax.set_title("MVTec AD defect region sizes (sup_train + test)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True)
    p.add_argument("--splits_dir", default="data/splits/mvtec")
    p.add_argument("--categories", nargs="+", default=MVTEC_FOCUS_CATEGORIES)
    p.add_argument("--results_dir", default="results")
    args = p.parse_args()

    rows = []
    for cat in args.categories:
        rows += region_rows(load_split(Path(args.splits_dir) / f"{cat}.csv", args.data_root))
    regions = pd.DataFrame(rows)

    tables = Path(args.results_dir) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    regions.round({"area_pct": 5}).to_csv(tables / "defect_regions_mvtec.csv", index=False,
                                          lineterminator="\n")
    summary = summarize(regions)
    summary.to_csv(tables / "defect_size_summary.csv", lineterminator="\n")
    plot_hist(regions, Path(args.results_dir) / "figures" / "defect_size_hist.png")
    print(summary.to_string())


if __name__ == "__main__":
    main()
