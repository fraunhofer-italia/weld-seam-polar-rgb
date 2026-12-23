"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

COCO copies of the PolarSens cross-validation folds (build_cv_folds.py) for the
transformers (RF-DETR cross-validation).
For every fold, polarsens_cv/fold<k>/{train,valid,test} (YOLO-seg layout) is
mirrored to polarsens_cv/fold<k>/coco/{train,valid,test} in the Roboflow COCO
layout (images linked next to _annotations.coco.json). Images and labels are
the same as those used by the YOLOv11-n cross-validation runs.

Usage:
    python scripts/build_cv_coco.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_rgb_splits import to_coco  # noqa: E402
import paths  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(paths.DS, "polarsens_cv"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    for k in range(args.folds):
        fold = os.path.join(args.root, f"fold{k}")
        for sp in ("train", "valid", "test"):
            to_coco(os.path.join(fold, sp), os.path.join(fold, "coco", sp))
            n = len([f for f in os.listdir(os.path.join(fold, "coco", sp)) if not f.endswith(".json")])
            print(f"fold{k}/{sp}: {n} images")


if __name__ == "__main__":
    main()
