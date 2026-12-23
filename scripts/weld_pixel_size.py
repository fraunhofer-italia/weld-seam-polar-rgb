"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Median weld (seam) width in pixels after each model's input resize (YOLO
letterbox, RF-DETR square resize, Mask2Former shortest/longest edge): the
short side of the minimum-area rectangle enclosing each annotated weld.

  python scripts/weld_pixel_size.py

Every annotated image of each set. The six maps of a PolarSens scene share one
annotation and one image size, so each scene is counted once.
"""
import glob
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

SETS = {  # name -> (folders holding images/ and labels/, YOLO input size)
    "RGB controlled": (["rgb_controlled"], 1920),
    "RGB industrial": (["rgb_industrial"], 1920),
    "PolarSens": (["polarsens/train", "polarsens/valid", "polarsens/test"], 2464),
    "Close-range": (["close_range"], 1920),
}


def models(W, H, yolo):
    s = yolo / max(W, H)
    m = min(1024 / min(W, H), 1280 / max(W, H))
    return {"YOLO": (s, s), "RF-DETR": (1120 / W, 1120 / H), "Mask2Former": (m, m)}


def main():
    for name, (folders, yolo) in SETS.items():
        sizes, stats = set(), {}
        for folder in folders:
            d = os.path.join(paths.DATA, folder)
            for lbl in sorted(glob.glob(os.path.join(d, "labels", "*.txt"))):
                stem = os.path.splitext(os.path.basename(lbl))[0]
                imgs = glob.glob(os.path.join(d, "images", stem + ".*"))
                if not imgs:
                    continue
                W, H = Image.open(imgs[0]).size
                sizes.add((W, H))
                for line in open(lbl):
                    v = line.split()[1:]
                    if len(v) < 6:
                        continue
                    p = np.array(v, float).reshape(-1, 2) * [W, H]
                    for mname, (sx, sy) in models(W, H, yolo).items():
                        (_, _), (a, b), _ = cv2.minAreaRect((p * [sx, sy]).astype(np.float32))
                        stats.setdefault(mname, []).append((min(a, b), max(a, b)))
        print(f"== {name}  original sizes: {sorted(sizes)}")
        W, H = sorted(sizes)[0]
        for mname, v in stats.items():
            v = np.array(v)
            sx, sy = models(W, H, yolo)[mname]
            print(f"   {mname:12s} input {round(W * sx)}x{round(H * sy)}  n={len(v)}  seam width px "
                  f"median {np.median(v[:, 0]):6.1f} [p25 {np.percentile(v[:, 0], 25):5.1f}, "
                  f"p75 {np.percentile(v[:, 0], 75):5.1f}]")


if __name__ == "__main__":
    main()
