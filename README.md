# Project 21: Industrial Visual Defect and Anomaly Detection

CENG391 term project. We build a quality-inspection system for scratches, cracks,
missing components and surface anomalies, and compare two approaches under the
same test protocol and the same metrics:

- **Anomaly detection** trained only on normal (defect-free) samples
  (PatchCore, PaDiM, EfficientAD, FastFlow/STFPM, DRAEM via Anomalib)
- **Supervised** defect classification / segmentation / detection
  (ResNet-50 / EfficientNet-B0 + Grad-CAM, U-Net / DeepLabV3+, YOLO)

Both approaches produce localization heatmaps. We also study sensitivity to small
defects and robustness to domain shift.

## Data

Datasets are **not** stored in this repository.

| Dataset | Role | License |
|---|---|---|
| [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) | Main benchmark | CC BY-NC-SA 4.0 |
| VisA | Second benchmark / transfer | CC BY 4.0 |
| MVTec AD 2 | Natural illumination shift | CC BY-NC-SA 4.0 |

Keep only the **unextracted archive** on Google Drive:
`MyDrive/391/data/archives/mvtec_anomaly_detection.tar.xz`.
At the start of each Colab session, copy it to the local disk and extract it under
`/content/data/mvtec` (see [Running on Colab](#running-on-colab)). Reading thousands of
small files directly from the Drive mount is very slow; one large copy is fast.

Pass the dataset path to scripts with `--data_root`; never hard-code local paths.

**Focus categories:** `metal_nut`, `screw`, `tile`, `transistor`, `cable`, `carpet`
(MVTec AD), `capsules`, `pcb1` (VisA).

## Split protocol

- Anomaly models are trained on `train/good` only.
- 10% of `train/good` is held out as a normal validation set (threshold selection).
- Defective test images are split 50/50, stratified by defect type, into
  `sup_train` (supervised training) and the shared `test` set.
- 30% of `test/good` also goes to `sup_train` (label 0). Without it, every defective training
  image comes from `test/` and every normal one from `train/`, and a supervised model can learn
  the folder instead of the defect. The defective split does not depend on this ratio.
- Splits are generated once with a fixed seed and committed to `data/splits/`.
  **All models are evaluated on the same `test` split.**

## Repository layout

```
configs/          experiment configs (YAML)
data/splits/      split CSVs (committed)
src/industrial_ad/        installable Python package
  common/                 image I/O, shared predict() interface
  data/                   dataset loading, split generation
  anomaly/                anomaly detection models
  supervised/             supervised models + Grad-CAM
  eval/                   shared metrics module (image AUROC, pixel AUROC, AUPRO, F1)
  app/                    Gradio prototype
scripts/          entry points for training / evaluation
notebooks/        thin Colab runners (clone repo, run scripts)
results/          small result tables and figures
```

## Running on Colab

```python
from google.colab import drive, userdata
drive.mount('/content/drive')

token = userdata.get('GITHUB_TOKEN')   # stored in Colab "Secrets", never in the notebook
!git clone https://{token}@github.com/YasarUST/ceng391-anomaly_detection.git
%cd ceng391-anomaly_detection
!pip install -q -e ".[app]"

# Extract the dataset to the fast local disk (once per session)
import os
ARCHIVE   = "/content/drive/MyDrive/391/data/archives/mvtec_anomaly_detection.tar.xz"
DATA_ROOT = "/content/data/mvtec"
CATEGORIES = "metal_nut screw tile transistor cable carpet"
if not os.path.exists(DATA_ROOT):
    os.makedirs(DATA_ROOT)
    !cp "{ARCHIVE}" /content/mvtec.tar.xz
    !tar -xf /content/mvtec.tar.xz -C {DATA_ROOT} {CATEGORIES}
    !rm /content/mvtec.tar.xz
```

Checkpoints and other outputs that must survive the session are written to Drive under
`MyDrive/391/checkpoints/<model>/<category>/seed<N>/` and `MyDrive/391/outputs/`.

## Local install

```bash
pip install -e ".[app,dev]"   # editable install: code changes apply without reinstalling
pytest                        # run tests
```

```python
from industrial_ad.eval import metrics   # import the package from anywhere
```

## Workflow

- `main` always works; nobody pushes to it directly.
- One branch per task, named `<member>/<task>` (e.g. `yasar/split-csv`).
- Merge through a pull request reviewed by the other member.
