# Polarimetric versus RGB imaging for weld seam segmentation

Code for the paper *Polarimetric versus RGB imaging for weld seam segmentation*:
dataset building, training and evaluation of YOLOv11/YOLOv8-seg, RF-DETR-Seg-S
and Mask2Former.

- Dataset: [fhi/weld-seam-polar-rgb](https://huggingface.co/datasets/fhi/weld-seam-polar-rgb) (CC BY 4.0)
- Checkpoints: [YOLO](https://huggingface.co/fhi/weld-seam-polar-rgb-yolo) (AGPL-3.0),
  [RF-DETR](https://huggingface.co/fhi/weld-seam-polar-rgb-rfdetr) (Apache-2.0),
  [Mask2Former](https://huggingface.co/fhi/weld-seam-polar-rgb-mask2former)

## Setup

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
python3.11 -m venv .venv-tf && .venv-tf/bin/pip install -r requirements-transformers.txt
export WELDSEG_PREDICT_PY=$PWD/.venv-tf/bin/python

hf download fhi/weld-seam-polar-rgb --repo-type dataset --local-dir data
hf download fhi/weld-seam-polar-rgb-yolo --local-dir work/models/yolo
hf download fhi/weld-seam-polar-rgb-rfdetr --local-dir work/models/rfdetr
hf download fhi/weld-seam-polar-rgb-mask2former --local-dir work/models/mask2former
```

Other locations can be set with `WELDSEG_DATA`, `WELDSEG_WORK` and
`WELDSEG_MODELS` (see `scripts/paths.py`).

## Reproduce

```bash
source .venv/bin/activate
bash reproduce/01_build_datasets.sh   # derived training sets
bash reproduce/02_train.sh            # optional: retrain
bash reproduce/03_evaluate.sh         # metrics and figures
```

The metrics are written to `work/eval_cache/summary_*.csv`, one file per group
of runs (`scripts/eval/manifest.py`). Inference runs on the CPU, as for the
paper; with the released checkpoints the metrics match the paper exactly.

The channel-fusion models of the paper need a modified Ultralytics and are not
released.

## License

Code: [MIT](LICENSE). Dataset and checkpoints: see their pages.

## Citation

The paper is under review; the reference will be added here.
