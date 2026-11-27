"""Evaluate a trained ResNet-50 on the shared test split (same protocol as run_anomaly.py).

Example (Colab):

    python -m industrial_ad.supervised.evaluate --category metal_nut \
        --data_root /content/data/mvtec \
        --ckpt_root /content/drive/MyDrive/391/checkpoints \
        --out_root /content/drive/MyDrive/391/outputs

Reads  ``<ckpt_root>/resnet50/<category>/seed<N>/final.pt``
Writes ``<out_root>/resnet50/<category>/seed<N>/{metrics.json, predictions.npz}``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from industrial_ad.common.evaluation import evaluate_split, per_defect_type, save_evaluation
from industrial_ad.supervised.resnet import ResNetPredictor
from industrial_ad.supervised.train import FINAL_CKPT, MODEL_NAME


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--category", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--ckpt_root", required=True, help="checkpoint root, e.g. .../391/checkpoints")
    p.add_argument("--out_root", required=True, help="results root, e.g. .../391/outputs")
    p.add_argument("--split_csv", default=None, help="default: data/splits/mvtec/<category>.csv")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    args = p.parse_args(argv)

    run = Path(MODEL_NAME) / args.category / f"seed{args.seed}"
    ckpt = Path(args.ckpt_root) / run / FINAL_CKPT
    csv = args.split_csv or f"data/splits/mvtec/{args.category}.csv"

    predictor = ResNetPredictor(ckpt)
    result = evaluate_split(predictor, csv, args.data_root, args.eval_size, args.batch_size)
    extra = {"model": MODEL_NAME, "category": args.category, "seed": args.seed,
             "checkpoint": str(ckpt), "train_config": predictor.config}
    summary = {**extra, **{k: v for k, v in result.items() if k != "arrays"}}
    print(json.dumps({k: v for k, v in summary.items() if k != "train_config"}, indent=2))
    print(per_defect_type(result).to_string())

    out_dir = save_evaluation(result, Path(args.out_root) / run, extra)
    print("saved to", out_dir)
    return result


if __name__ == "__main__":
    main()
