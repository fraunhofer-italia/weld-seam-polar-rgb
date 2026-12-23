#!/usr/bin/env bash
# Builds every derived dataset from the released data into <work>/datasets.
# All augmentation is deterministic (fixed seeds), so the datasets are the
# ones used for the released checkpoints.
source "$(dirname "$0")/common.sh"

# PolarSens, fixed split: COCO copy of the Roboflow-augmented training set (transformers)
"$PY" scripts/yolo_to_coco.py

# PolarSens, within-sensor ablation and replication control (A/B/C, intensity and
# single-map arms), then the variants with the AoLP hue corrected (D, S_aolp_corr, T_stokes)
"$PY" scripts/build_multimap_variants.py --variants 5
"$PY" scripts/build_multimap_variants.py --only-corrected

# PolarSens, 5-fold cross-validation over the 67 scenes (YOLO layout and COCO copy)
"$PY" scripts/build_cv_folds.py
"$PY" scripts/build_cv_coco.py

# RGB, 3-fold cross-validation over groups of photos (paper recipe, matched set, COCO copy).
# The released checkpoints were trained on copies augmented with OpenCV 4.10.0 (controlled)
# and 5.0.0 (industrial, PolarSens): with these versions the augmented images are identical
# byte for byte, other versions differ by less than one grey level on average.
"$TPY" scripts/build_rgb_splits.py --dataset lab
"$PY" scripts/build_rgb_splits.py --dataset industrial

# controlled RGB: synthetic zoom and rotation of each test fold
for f in 0 1 2; do
  "$PY" scripts/eval/sweep.py --split "$DS/rgb_split/lab/fold$f/paper_coco/test" \
    --dest "$DS/rgb_split/lab/fold$f/sweep"
done
