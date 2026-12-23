"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Synthetic distance and in-plane angle sweep. From one test split it writes transformed copies, varying one
factor at a time and keeping everything else fixed:

  zoom<z>   central crop of 1/z of the image, resized back to the original
            size: the scene looks as if the camera were z times closer
            (welds z times wider in pixels; welds cut by the crop are clipped).
  rot<a>    rotation by a degrees about the image centre, same canvas, black
            corners (masks rotated and clipped identically).

Output: <dest>/<factor>/{images,labels} in YOLO layout, evaluated like any
other split (predict.py / metrics.py), with the operating threshold taken
from the model's original validation split.

  python scripts/eval/sweep.py \
      --split <yolo or coco test split> --dest <dest>
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_split  # noqa: E402

ZOOMS = (1.0, 1.25, 1.5, 1.75, 2.0)
ANGLES = (15, 30, 45, 60, 90)


def polys_of(gt, img_id):
    out = []
    for a in gt["annotations"]:
        if a["image_id"] == img_id:
            for seg in a["segmentation"]:
                out.append(np.array(seg, float).reshape(-1, 2))
    return out


def clip_poly(mask_shape, pts):
    """Rasterise, clip to the canvas and return the outer contours (pixels)."""
    h, w = mask_shape
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(float) for c in cs if len(c) >= 3 and cv2.contourArea(c) >= 4]


def write(dest, factor, name, img, polys):
    d = os.path.join(dest, factor)
    os.makedirs(os.path.join(d, "images"), exist_ok=True)
    os.makedirs(os.path.join(d, "labels"), exist_ok=True)
    h, w = img.shape[:2]
    cv2.imwrite(os.path.join(d, "images", name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(os.path.join(d, "labels", name + ".txt"), "w") as f:
        for p in polys:
            f.write("0 " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in p) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--dest", required=True)
    args = ap.parse_args()
    gt, img_dir = load_split(args.split)
    dest = os.path.abspath(os.path.expanduser(args.dest))
    for im in gt["images"]:
        img = cv2.imread(os.path.join(img_dir, im["file_name"]))
        h, w = img.shape[:2]
        name = os.path.splitext(im["file_name"])[0]
        P = polys_of(gt, im["id"])
        for z in ZOOMS:
            # affine: scale by z about the centre
            A = np.array([[z, 0, (1 - z) * w / 2], [0, z, (1 - z) * h / 2]])
            out = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR)
            polys = [q for p in P for q in clip_poly((h, w), p @ A[:, :2].T + A[:, 2])]
            write(dest, f"zoom{z:g}", name, out, polys)
        for a in ANGLES:
            A = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
            out = cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR)
            polys = [q for p in P for q in clip_poly((h, w), p @ A[:, :2].T + A[:, 2])]
            write(dest, f"rot{a}", name, out, polys)
    print(f"{len(gt['images'])} images x {len(ZOOMS) + len(ANGLES)} factors -> {dest}")


if __name__ == "__main__":
    main()
