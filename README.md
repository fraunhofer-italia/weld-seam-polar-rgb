# Polarimetric versus RGB imaging for weld seam segmentation

Code for the paper *Polarimetric versus RGB imaging for weld seam
segmentation*: building the training sets, training the six segmentation models
(YOLOv11-n/s/m-seg, YOLOv8-s-seg, RF-DETR-Seg-S, Mask2Former Swin-S) and
evaluating them under one `pycocotools` protocol.

| | |
| --- | --- |
| Dataset | [fhi/weld-seam-polar-rgb](https://huggingface.co/datasets/fhi/weld-seam-polar-rgb) (CC BY 4.0) |
| YOLO checkpoints | [fhi/weld-seam-polar-rgb-yolo](https://huggingface.co/fhi/weld-seam-polar-rgb-yolo) (AGPL-3.0) |
| RF-DETR checkpoints | [fhi/weld-seam-polar-rgb-rfdetr](https://huggingface.co/fhi/weld-seam-polar-rgb-rfdetr) (Apache-2.0) |
| Mask2Former checkpoints | [fhi/weld-seam-polar-rgb-mask2former](https://huggingface.co/fhi/weld-seam-polar-rgb-mask2former) |

## Setup

Two Python 3.11 environments, as used for the paper: one for dataset building,
YOLO training and the metrics, one for the transformers and for the
predictions of all models.

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
python3.11 -m venv .venv-tf && .venv-tf/bin/pip install -r requirements-transformers.txt
export WELDSEG_PREDICT_PY=$PWD/.venv-tf/bin/python   # used by scripts/eval/run_predict.py
```

Folders (environment variables, see `scripts/paths.py`):

| Variable | Default | Content |
| --- | --- | --- |
| `WELDSEG_DATA` | `data/` | the released dataset |
| `WELDSEG_WORK` | `work/` | derived datasets, prediction cache, summaries |
| `WELDSEG_MODELS` | `work/models/` | checkpoints: `yolo/`, `rfdetr/`, `mask2former/` |

```bash
hf download fhi/weld-seam-polar-rgb --repo-type dataset --local-dir data
# released checkpoints (optional, about 6 GB)
hf download fhi/weld-seam-polar-rgb-yolo --local-dir work/models/yolo
hf download fhi/weld-seam-polar-rgb-rfdetr --local-dir work/models/rfdetr
hf download fhi/weld-seam-polar-rgb-mask2former --local-dir work/models/mask2former
```

## Reproducing the paper

```bash
source .venv/bin/activate
bash reproduce/01_build_datasets.sh       # derived datasets, deterministic (fixed seeds)
bash reproduce/02_train.sh [block]        # optional: retrain into work/models
bash reproduce/03_evaluate.sh             # predictions, metrics, summaries, figures
```

`03_evaluate.sh` evaluates every checkpoint found in `WELDSEG_MODELS`, released
or retrained. Each released checkpoint folder also holds the training
arguments (`args.yaml` or `training_config.json`) and the training log.

| Paper | Runs (`scripts/eval/manifest.py`) | Summary (`work/eval_cache`) |
| --- | --- | --- |
| Controlled and industrial RGB, close-range, sweep | `rgbs_*` | `summary_*_rgbs.csv` |
| PolarSens, fixed split | `paper_polar_*` | `summary_*_paper_polar.csv` |
| PolarSens, cross-validation | `r21_cv_*` (YOLOv11-n), `r26_rfdetr_cv_*` | `summary_*_r21.csv`, `summary_*_r26.csv` |
| Replication control, within-sensor ablation | `r12_*`, `r13_*`, `r15_*`, `r16_*` | `summary_*_r1?.csv` |
| Seam width in pixels | `scripts/weld_pixel_size.py` | printed |
| Latency | `scripts/eval_transformers.py` | `work/results_ledger.csv` |

### Protocol

- Mask mAP50 and mAP50-95 from `pycocotools` on all predictions with
  confidence at least 0.01.
- Operating point: the confidence that maximizes F1 on the validation split,
  applied unchanged to the test split. It is used for precision, recall,
  Boundary IoU and the centerline metrics.
- PolarSens per weld: the six maps of a scene are merged by majority vote
  (four of six), one sample per weld.
- Details in `scripts/eval/metrics.py`.

### Notes

- The YOLO models are trained with Ultralytics 8.3.141. Online augmentation
  is off because the datasets are augmented offline.
- RF-DETR is trained and evaluated at 1120 px (1128 px at inference, the next
  multiple of the patch grid).
- The AoLP map encodes the polarization angle in the hue. Rotations of the
  image are compensated with the convention in `configs/aolp_convention.json`
  (see `scripts/aolp.py`).
- `01_build_datasets.sh` rebuilds the augmented sets used for the released
  checkpoints byte for byte with the pinned OpenCV versions (4.10.0 for
  controlled RGB, in the transformers environment; 5.0.0 for the others).
- The paper's metrics come from CPU inference (`run_predict.py --cpu`, the
  default in `03_evaluate.sh`); on the CPU the released checkpoints reproduce
  them exactly. GPU inference is faster but changes the scores slightly, and the
  operating threshold picked on the 12 validation images of a controlled-RGB fold
  can move with it: expect differences of about 0.01 in mAP and a few points in
  precision and recall.
- The fixed-split PolarSens models were trained on a training set augmented
  by the Roboflow export (`polarsens_roboflow_augmented`), which is released
  as is. All other augmented sets are rebuilt by `01_build_datasets.sh`.
- The two channel-fusion models of the paper (18-channel input and six
  parallel backbones) need a modified Ultralytics and are not released.

## License

Code: [MIT](LICENSE). Dataset and checkpoints: see their pages.

## Citation

The paper is under review; the reference will be added here.
