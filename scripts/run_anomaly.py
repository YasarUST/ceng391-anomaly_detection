"""Run an Anomalib 2.x anomaly model (PatchCore or PaDiM) on one MVTec AD category.

Example (Colab, GPU):
    python scripts/run_anomaly.py --model patchcore --category metal_nut \
        --data_root /content/data/mvtec --out_dir /content/drive/MyDrive/391/outputs

Protocol
- Fit on ``split == train`` only (normal images).
- Threshold from ``split == val`` (normal only), see ``metrics.threshold_from_normal``.
- Evaluate on ``split == test`` with ``industrial_ad.eval.metrics`` at ``--eval_size`` pixels.
- Anomalib's post-processing (score normalization), metrics and visualizer are disabled, so raw
  scores go straight into our metrics, exactly as for the supervised models.
- No center crop: the whole image is scored, so border defects are not cut away.
- Backbone and layers default to each model's Anomalib defaults
  (PatchCore: wide_resnet50_2, layer2+3; PaDiM: resnet18, layer1-3).

Writes ``metrics.json`` and ``predictions.npz`` to ``<local_dir>/<model>/<category>/seed<N>/``
and copies them to ``<out_dir>/<model>/<category>/seed<N>/``. Writing locally first is faster,
and results are not lost if the Drive mount misbehaves.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Padim, Patchcore
from anomalib.pre_processing import PreProcessor
from lightning.pytorch import seed_everything
from torchvision.transforms import v2

from industrial_ad.anomaly.views import build_folder_view, count_view, link_name
from industrial_ad.data.splits import load_split
from industrial_ad.eval.metrics import evaluate, threshold_from_normal

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MODELS = {"patchcore": Patchcore, "padim": Padim}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--category", required=True)
    p.add_argument("--data_root", required=True, help="folder that contains the categories")
    p.add_argument("--splits_dir", default="data/splits/mvtec")
    p.add_argument("--view_root", default="/content/views/mvtec")
    p.add_argument("--out_dir", required=True, help="final copy of metrics/predictions (Drive)")
    p.add_argument("--local_dir", default="/content/runs",
                   help="fast local disk for Anomalib/Lightning files and the first copy")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--eval_size", type=int, default=256, help="masks/maps are compared at this size")
    p.add_argument("--backbone", default=None, help="default: the model's Anomalib default")
    p.add_argument("--layers", nargs="+", default=None, help="default: the model's Anomalib default")
    p.add_argument("--coreset_ratio", type=float, default=0.1, help="PatchCore only")
    p.add_argument("--num_neighbors", type=int, default=9, help="PatchCore only")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=2)
    return p.parse_args()


def build_model(args):
    """Anomalib model with our pre-processing and Anomalib's post-processing turned off."""
    pre_processor = PreProcessor(transform=v2.Compose([
        v2.Resize((args.image_size, args.image_size), antialias=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]))
    kwargs = dict(pre_processor=pre_processor, post_processor=False, evaluator=False,
                  visualizer=False)
    if args.backbone is not None:
        kwargs["backbone"] = args.backbone
    if args.layers is not None:
        kwargs["layers"] = args.layers
    if args.model == "patchcore":
        kwargs.update(coreset_sampling_ratio=args.coreset_ratio, num_neighbors=args.num_neighbors)
    return MODELS[args.model](**kwargs)


def make_datamodule(args, view: Path, test_normal_dir: str) -> Folder:
    """Folder datamodule on our view. val = copy of test, so Anomalib never splits our test set."""
    dm = Folder(
        name=args.category,
        root=view,
        normal_dir="train/good",
        normal_test_dir=test_normal_dir,
        abnormal_dir="test/defect",
        mask_dir="masks/defect",
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        test_split_mode="from_dir",
        val_split_mode="same_as_test",
        seed=args.seed,
    )
    dm.setup()
    return dm


def collect(predictions) -> dict[str, tuple[float, np.ndarray]]:
    """file name -> (raw image score, raw anomaly map HxW)."""
    out = {}
    for batch in predictions:
        scores = batch.pred_score.detach().cpu().float().numpy().reshape(-1)
        maps = batch.anomaly_map.detach().cpu().float().numpy()
        maps = maps.reshape(len(scores), maps.shape[-2], maps.shape[-1])
        for path, score, amap in zip(batch.image_path, scores, maps):
            out[Path(path).name] = (float(score), amap)
    return out


def load_mask(path: str, size: int) -> np.ndarray:
    if not path:
        return np.zeros((size, size), dtype=np.uint8)
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return (cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def resize_map(amap: np.ndarray, size: int) -> np.ndarray:
    if amap.shape == (size, size):
        return amap
    return cv2.resize(amap, (size, size), interpolation=cv2.INTER_LINEAR)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, workers=True)
    csv_path = Path(args.splits_dir) / f"{args.category}.csv"
    df = load_split(csv_path, args.data_root)

    view = build_folder_view(csv_path, args.data_root, args.view_root)
    print("view:", view, count_view(view).to_dict())

    model = build_model(args)
    run_name = Path(args.model) / args.category / f"seed{args.seed}"
    run_dir = Path(args.local_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    engine = Engine(default_root_dir=str(run_dir / "anomalib"), accelerator="auto", devices=1)

    # 1) Fit on train/good (PatchCore: memory bank, PaDiM: per-patch Gaussians).
    dm_test = make_datamodule(args, view, test_normal_dir="test/good")
    t0 = time.time()
    engine.fit(model=model, datamodule=dm_test)
    fit_seconds = time.time() - t0

    # 2) Predict on the shared test split.
    t0 = time.time()
    test_pred = collect(engine.predict(model=model, dataloaders=dm_test.test_dataloader()))
    predict_seconds = time.time() - t0

    # 3) Predict on val normals (threshold). Same datamodule recipe, val/good as test normals.
    dm_val = make_datamodule(args, view, test_normal_dir="val/good")
    val_pred = collect(engine.predict(model=model, dataloaders=dm_val.test_dataloader()))
    val_names = {link_name(p) for p in df.loc[df["split"] == "val", "path"]}
    val_scores = [val_pred[n][0] for n in sorted(val_names)]
    threshold = threshold_from_normal(val_scores)

    # 4) Align with the CSV (our labels and masks, not Anomalib's) and score.
    test = df[df["split"] == "test"].sort_values("path").reset_index(drop=True)
    names = [link_name(p) for p in test["path"]]
    missing = [n for n in names if n not in test_pred]
    if missing:
        raise RuntimeError(f"{len(missing)} test images have no prediction, e.g. {missing[:3]}")

    labels = test["label"].to_numpy()
    scores = np.array([test_pred[n][0] for n in names])
    maps = np.stack([resize_map(test_pred[n][1], args.eval_size) for n in names])
    masks = np.stack([load_mask(m, args.eval_size) for m in test["abs_mask_path"]])

    results = evaluate(labels, scores, masks, maps, threshold=threshold)
    summary = {
        "model": args.model,
        "category": args.category,
        "seed": args.seed,
        "n_test": int(len(test)),
        "n_test_defective": int(labels.sum()),
        "n_val": len(val_scores),
        "fit_seconds": round(fit_seconds, 1),
        "predict_seconds": round(predict_seconds, 1),
        "config": {k: v for k, v in vars(args).items()
                   if k not in {"data_root", "view_root", "out_dir", "local_dir"}},
        # Round metrics for readability, never thresholds: small-scale scores would collapse to 0.
        **{k: v if "threshold" in k else round(v, 4) for k, v in results.items()},
    }
    print(json.dumps(summary, indent=2))  # print first: results survive any I/O error below

    files = {"metrics.json": run_dir / "metrics.json",
             "predictions.npz": run_dir / "predictions.npz"}
    files["metrics.json"].write_text(json.dumps(summary, indent=2))
    np.savez_compressed(files["predictions.npz"], paths=test["path"].to_numpy(),
                        labels=labels, scores=scores, maps=maps.astype(np.float16),
                        val_scores=np.array(val_scores))
    print("saved locally to", run_dir)

    final_dir = Path(args.out_dir) / run_name
    try:
        final_dir.mkdir(parents=True, exist_ok=True)
        for name, src in files.items():
            shutil.copyfile(src, final_dir / name)
        print("copied to", final_dir)
    except OSError as err:
        print(f"WARNING: could not copy to {final_dir} ({err}); files are still in {run_dir}")


if __name__ == "__main__":
    main()
