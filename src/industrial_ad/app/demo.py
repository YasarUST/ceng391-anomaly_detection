"""Gradio demo: upload a product image, get OK / NG and a Grad-CAM heat map from ResNet-50.

Uses the trained ``final.pt`` of each category and the threshold saved in its ``metrics.json``
(``threshold_from_normal`` on the normal val images), so the demo makes the same decision as the
reported F1.

Example (Colab, renders inline and prints a public link):

    python -m industrial_ad.app.demo \
        --ckpt_root /content/drive/MyDrive/391/checkpoints_v2 \
        --results_root /content/drive/MyDrive/391/outputs_v2 \
        --data_root /content/data/mvtec --share

Needs, per category: ``<ckpt_root>/resnet50/<cat>/seed<N>/final.pt`` and
``<results_root>/resnet50/<cat>/seed<N>/metrics.json``. Categories missing either are skipped.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from industrial_ad.data.splits import load_split
from industrial_ad.supervised.resnet import ResNetPredictor
from industrial_ad.supervised.train import FINAL_CKPT, MODEL_NAME


@dataclass(frozen=True)
class Run:
    """One trained model the demo can serve."""

    category: str
    ckpt: Path
    metrics: dict
    display_max: float | None  # heat-map value drawn as full red; None -> per-image max

    @property
    def threshold(self) -> float:
        return float(self.metrics["threshold"])


def display_max(npz_path: Path, q: float = 99.5) -> float | None:
    """Common colour scale for a category: a high percentile of all its test heat maps.

    With a per-image scale every map looks "hot" somewhere, even on a normal image. A fixed
    scale per category keeps normal images cool and makes maps comparable between images.
    """
    if not npz_path.exists():
        return None
    with np.load(npz_path) as arrays:  # only "maps" is read, so no allow_pickle needed
        maps = arrays["maps"].astype(np.float32)
    value = float(np.percentile(maps, q))
    return value if value > 0 else None


def find_runs(ckpt_root: str | Path, results_root: str | Path, seed: int = 42) -> dict[str, Run]:
    """Categories that have both a checkpoint and evaluation results for ``seed``."""
    runs = {}
    for metrics_path in sorted(Path(results_root).glob(f"{MODEL_NAME}/*/seed{seed}/metrics.json")):
        category = metrics_path.parents[1].name
        ckpt = Path(ckpt_root) / MODEL_NAME / category / f"seed{seed}" / FINAL_CKPT
        if not ckpt.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        runs[category] = Run(category, ckpt, metrics,
                             display_max(metrics_path.parent / "predictions.npz"))
    return runs


def overlay(img: np.ndarray, amap: np.ndarray, vmax: float | None = None,
            alpha: float = 0.5) -> np.ndarray:
    """Draw the heat map on the image; cold pixels stay untouched, hot ones turn red."""
    scale = vmax or float(amap.max()) or 1.0
    heat = np.clip(amap / scale, 0.0, 1.0)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB).astype(np.float32)
    # Blend weight follows the heat, so a zero map leaves the image exactly as it was.
    weight = alpha * heat[..., None]
    return (img * (1.0 - weight) + color * weight).round().astype(np.uint8)


def example_images(data_root: str | Path, categories: list[str],
                   splits_dir: str | Path = "data/splits/mvtec",
                   per_category: int = 3) -> list[list[str]]:
    """A few test images per category: one normal, then one per defect type."""
    examples = []
    for category in categories:
        csv = Path(splits_dir) / f"{category}.csv"
        if not csv.exists():
            continue
        test = load_split(csv, data_root)
        test = test[test["split"] == "test"].sort_values("path")
        picks = [test[test["label"] == 0].head(1)]
        picks += [g.head(1) for _, g in test[test["label"] == 1].groupby("defect_type")]
        chosen = pd.concat(picks).head(per_category)
        examples += [[category, p] for p in chosen["abs_path"] if Path(p).exists()]
    return examples


class Demo:
    """Holds one predictor per category, loaded on first use."""

    def __init__(self, runs: dict[str, Run], device: str | None = None) -> None:
        if not runs:
            raise ValueError("no trained runs to serve")
        self.runs = runs
        self.device = device
        self._predictors: dict[str, ResNetPredictor] = {}

    def predictor(self, category: str) -> ResNetPredictor:
        if category not in self._predictors:
            run = self.runs[category]
            self._predictors[category] = ResNetPredictor(run.ckpt, threshold=run.threshold,
                                                         device=self.device)
        return self._predictors[category]

    def describe(self, category: str) -> str:
        m = self.runs[category].metrics
        return (f"Test results for this model: image AUROC **{m['image_auroc']:.3f}**, "
                f"F1 **{m['f1']:.3f}** at threshold {m['threshold']:.4g} "
                f"({m['n_test']} test images, {m['n_test_defective']} defective).")

    def inspect(self, category: str, img: np.ndarray | None) -> tuple[str, np.ndarray | None]:
        """Gradio callback: (verdict markdown, overlay image)."""
        if img is None:
            return "Upload an image first.", None
        run = self.runs[category]
        out = self.predictor(category).predict(img)
        verdict = (f"## {out['label']}\n"
                   f"P(NG) = {out['score']:.4g} "
                   f"{'≥' if out['label'] == 'NG' else '<'} threshold {run.threshold:.4g}")
        return verdict, overlay(img, out["anomaly_map"], run.display_max)


def build_app(demo: Demo, examples: list[list[str]] | None = None):
    import gradio as gr  # optional dependency: pip install -e ".[app]"

    categories = sorted(demo.runs)
    with gr.Blocks(title="Industrial defect detection") as app:
        gr.Markdown("# Industrial visual defect detection\n"
                    "ResNet-50 classifier (OK / NG) fine-tuned on MVTec AD. "
                    "The heat map is the Grad-CAM of the NG class: where the model looked.")
        with gr.Row():
            with gr.Column():
                category = gr.Dropdown(categories, value=categories[0], label="Category")
                info = gr.Markdown(demo.describe(categories[0]))
                image = gr.Image(type="numpy", image_mode="RGB", label="Input image")
                button = gr.Button("Inspect", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                heat = gr.Image(label="Grad-CAM overlay", interactive=False)
        category.change(demo.describe, category, info)
        button.click(demo.inspect, [category, image], [verdict, heat])
        if examples:
            gr.Examples(examples, [category, image], label="Test images")
    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt_root", required=True, help="e.g. .../391/checkpoints_v2")
    p.add_argument("--results_root", required=True, help="e.g. .../391/outputs_v2")
    p.add_argument("--data_root", default=None, help="adds example test images")
    p.add_argument("--splits_dir", default="data/splits/mvtec")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--share", action="store_true", help="public gradio.live link (Colab)")
    p.add_argument("--port", type=int, default=7860)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    runs = find_runs(args.ckpt_root, args.results_root, args.seed)
    if not runs:
        raise SystemExit(f"no runs: need {args.ckpt_root}/{MODEL_NAME}/<cat>/seed{args.seed}/"
                         f"{FINAL_CKPT} and {args.results_root}/{MODEL_NAME}/<cat>/"
                         f"seed{args.seed}/metrics.json")
    print("serving:", ", ".join(sorted(runs)))
    examples = (example_images(args.data_root, sorted(runs), args.splits_dir)
                if args.data_root else None)
    build_app(Demo(runs, args.device), examples).launch(share=args.share,
                                                        server_port=args.port)


if __name__ == "__main__":
    main()
