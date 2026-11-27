"""Re-evaluate saved anomaly-model predictions on the test split of new split CSVs.

Use this when only the test set shrank (e.g. some ``test/good`` images moved to ``sup_train``):
the model was fitted on ``train`` and thresholded on ``val``, neither of which changed, so its
saved test predictions are still valid. We keep the rows that are still in ``test`` and recompute
the metrics. No GPU, no Anomalib.

Example (Colab):
    python scripts/reeval_subset.py --runs_dir /content/drive/MyDrive/391/outputs \
        --out_dir /content/drive/MyDrive/391/outputs_v2 --data_root /content/data/mvtec

Reads  ``<runs_dir>/<model>/<category>/seed<N>/{metrics.json,predictions.npz}``.
Writes the same layout under ``<local_dir>`` first, then copies it to ``<out_dir>``, plus
``reeval_summary.csv`` with old and new metrics side by side.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from industrial_ad.data.masks import load_mask
from industrial_ad.data.splits import load_split
from industrial_ad.eval.metrics import evaluate, threshold_from_normal

METRICS = ["image_auroc", "f1", "best_f1", "pixel_auroc", "aupro"]


def reeval_run(run_dir: Path, df: pd.DataFrame) -> tuple[dict, dict]:
    """Return (new metrics.json dict, filtered predictions) for one saved run."""
    old = json.loads((run_dir / "metrics.json").read_text())
    pred = np.load(run_dir / "predictions.npz", allow_pickle=True)
    index = {p: i for i, p in enumerate(pred["paths"])}

    test = df[df["split"] == "test"]
    missing = [p for p in test["path"] if p not in index]
    if missing:
        raise RuntimeError(f"{run_dir}: {len(missing)} new test images were never predicted, "
                           f"e.g. {missing[:3]}; the defect split changed, rerun the model")
    rows = np.array([index[p] for p in test["path"]])
    labels = test["label"].to_numpy()
    if not np.array_equal(pred["labels"][rows], labels):
        raise RuntimeError(f"{run_dir}: labels differ between saved predictions and new CSV")

    # val did not change, so the threshold must come out the same as in the original run.
    val_scores = pred["val_scores"]
    threshold = threshold_from_normal(val_scores)
    # Runs made before thresholds were stored unrounded keep a 4-decimal value.
    saved = old["threshold"]
    if not (np.isclose(threshold, saved, rtol=1e-6, atol=0) or round(threshold, 4) == saved):
        raise RuntimeError(f"{run_dir}: threshold {threshold} != saved {old['threshold']}")

    scores = pred["scores"][rows]
    maps = pred["maps"][rows].astype(np.float32)
    size = maps.shape[-1]
    masks = np.stack([load_mask(m, size) for m in test["abs_mask_path"]])
    results = evaluate(labels, scores, masks, maps, threshold=threshold)

    new = {k: v for k, v in old.items() if k not in results}
    new.update({
        "n_test": int(len(test)),
        "n_test_defective": int(labels.sum()),
        "reevaluated_from": str(run_dir),
        "n_test_before": old["n_test"],
        **{k: v if "threshold" in k else round(v, 4) for k, v in results.items()},
    })
    filtered = {"paths": test["path"].to_numpy(), "labels": labels, "scores": scores,
                "maps": pred["maps"][rows], "val_scores": val_scores}
    return new, {"old": old, "files": filtered}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs_dir", required=True, help="root of the original runs")
    p.add_argument("--out_dir", required=True, help="final copy of the re-evaluated runs")
    p.add_argument("--data_root", required=True, help="folder that contains the categories")
    p.add_argument("--splits_dir", default="data/splits/mvtec")
    p.add_argument("--local_dir", default="/content/runs_reeval")
    p.add_argument("--models", nargs="+", default=None, help="default: every model in runs_dir")
    args = p.parse_args()

    runs_dir, local_dir = Path(args.runs_dir), Path(args.local_dir)
    run_dirs = sorted(d.parent for d in runs_dir.glob("*/*/seed*/predictions.npz"))
    if args.models:
        run_dirs = [d for d in run_dirs if d.parents[1].name in args.models]
    if not run_dirs:
        raise SystemExit(f"no */*/seed*/predictions.npz under {runs_dir}")

    splits: dict[str, pd.DataFrame] = {}
    summary = []
    for run_dir in run_dirs:
        category = run_dir.parent.name
        if category not in splits:
            splits[category] = load_split(Path(args.splits_dir) / f"{category}.csv",
                                          args.data_root)
        new, extra = reeval_run(run_dir, splits[category])

        rel = run_dir.relative_to(runs_dir)
        out = local_dir / rel
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(new, indent=2))
        np.savez_compressed(out / "predictions.npz", **extra["files"])

        row = {"model": new["model"], "category": category, "seed": new["seed"],
               "n_test_before": new["n_test_before"], "n_test": new["n_test"]}
        for m in METRICS:
            row[f"{m}_before"] = extra["old"].get(m)
            row[m] = new.get(m)
        summary.append(row)
        print(f"{rel}: n_test {new['n_test_before']} -> {new['n_test']}, "
              f"auroc {extra['old']['image_auroc']} -> {new['image_auroc']}, "
              f"f1 {extra['old']['f1']} -> {new['f1']}")

    table = pd.DataFrame(summary).sort_values(["model", "category", "seed"])
    table.to_csv(local_dir / "reeval_summary.csv", index=False)
    print("\n" + table[["model", "category", "seed", "n_test"] + METRICS].to_string(index=False))

    # Copy to Drive only at the end: writing into new Drive folders directly can fail on Colab.
    try:
        shutil.copytree(local_dir, args.out_dir, dirs_exist_ok=True)
        print("copied to", args.out_dir)
    except OSError as err:
        print(f"WARNING: could not copy to {args.out_dir} ({err}); files are still in {local_dir}")


if __name__ == "__main__":
    main()
