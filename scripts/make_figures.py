"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Regenerates the two prediction figures of the paper (Fig. 4 qualitative
results, Fig. 5 close-range domain shift) from the cached predictions of
scripts/eval (<work>/eval_cache), so that the
figures use the same models, inference resolution and operating threshold
as the reported metrics:
  - models of the rebuilt RGB folds (the image shown is in the test fold of
    the model) and the seed-0 PolarSens checkpoint of the fixed split;
  - RF-DETR predictions at 1128 px, YOLO at native resolution;
  - predictions kept above the operating threshold of each run (confidence
    maximizing F1 on its validation split, summary_runs_*.csv).

Image selection. Fig. 4 shows YOLOv11-n in all three scenarios, each on the
test image with the median mask IoU of that model (pooled over the three RGB
test folds, each image scored by the model that did not see it; PolarSens:
the 30 test images of the seed-0 model of the fixed split); ties are broken by
fold and file name. Fig. 5 keeps the close-range image of the original
figure, whose IoU is typical of both models (YOLOv11-n median 0.00, RF-DETR
median 0.82 over the 62 images). No inference:
  python scripts/make_figures.py [--out DIR]
"""
import argparse
import ast
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image
from pycocotools import mask as mask_utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

CACHE = paths.CACHE
GT_COLOR = (0.20, 0.90, 0.20)
PRED_COLOR = (1.00, 0.25, 0.25)


def threshold(run):
    for f in ("summary_runs_rgbs.csv", "summary_runs_paper_polar.csv"):
        r = pd.read_csv(os.path.join(CACHE, f))
        row = r[r.name == run]
        if len(row):
            return float(row.thr.iloc[0])
    raise KeyError(run)


def masks(run, split, file_name):
    d = json.load(open(os.path.join(CACHE, f"{run}__{split}.json")))
    img_dir = d["meta"]["split"]
    if not os.path.exists(os.path.join(img_dir, "_annotations.coco.json")):
        img_dir = os.path.join(img_dir, "images")  # YOLO layout
    im = next(i for i in d["gt"]["images"] if i["file_name"] == file_name)
    h, w = im["height"], im["width"]
    gt = np.zeros((h, w), np.uint8)
    for a in d["gt"]["annotations"]:
        if a["image_id"] == im["id"]:
            seg = a["segmentation"]
            rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w)) if isinstance(seg, list) else seg
            gt = np.maximum(gt, mask_utils.decode(rle))
    thr = threshold(run)
    pred = np.zeros((h, w), np.uint8)
    n = 0
    for p in d["predictions"]:
        if p["image_id"] == im["id"] and p["score"] >= thr:
            seg = p["segmentation"]
            if isinstance(seg, str):
                seg = ast.literal_eval(seg)  # cached as str(dict) by predict.py
            if isinstance(seg["counts"], str):
                seg = dict(seg, counts=seg["counts"].encode())
            pred = np.maximum(pred, mask_utils.decode(seg))
            n += 1
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    iou = inter / union if union else 1.0
    return os.path.join(img_dir, file_name), gt, pred, iou, thr, n


def overlay(ax, path, gt, pred, title):
    ax.imshow(np.array(Image.open(path).convert("RGB")))
    ax.contour(gt, levels=[0.5], colors=[GT_COLOR], linewidths=2.5)
    if pred.any():
        ax.contour(pred, levels=[0.5], colors=[PRED_COLOR], linewidths=2.5, linestyles="dashed")
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def legend(fig, y):
    h = [Line2D([0], [0], color=GT_COLOR, lw=2.5, label="ground truth"),
         Line2D([0], [0], color=PRED_COLOR, lw=2.5, ls="dashed", label="prediction")]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=11, bbox_to_anchor=(0.5, y))


def median_image(runs, split="test"):
    """(run, file name) of the image with the median mask IoU over all runs."""
    rows = []
    for k, run in enumerate(runs):
        d = json.load(open(os.path.join(CACHE, f"{run}__{split}.json")))
        for im in d["gt"]["images"]:
            rows.append((masks(run, split, im["file_name"])[3], k, im["file_name"], run))
    med = np.median([r[0] for r in rows])
    _, _, fn, run = min(rows, key=lambda r: (abs(r[0] - med), r[1], r[2]))
    print(f"median IoU {med:.2f} over {len(rows)} images -> {run} {fn}")
    return run, fn


def fig_qualitative(out):
    lab = median_image([f"rgbs_lab_yolo11n-seg_f{f}_s0" for f in range(3)])
    ind = median_image([f"rgbs_industrial_yolo11n-seg_f{f}_s0" for f in range(3)])
    pol = median_image(["paper_polar_yolo11n-seg_s0"])
    panels = [
        (lab[0], "test", lab[1], "Controlled RGB\n(YOLOv11-n)"),
        (ind[0], "test", ind[1], "Industrial RGB\n(YOLOv11-n)"),
        (pol[0], "test", pol[1], "PolarSens multi-map\n(YOLOv11-n)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, (run, split, fn, title) in zip(axes, panels):
        path, gt, pred, iou, thr, n = masks(run, split, fn)
        print(f"{run} {fn}: thr {thr}, {n} predictions, mask IoU {iou:.2f}")
        overlay(ax, path, gt, pred, title)
    legend(fig, -0.02)
    fig.tight_layout()
    p = os.path.join(out, "Fig4.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_domain_shift(out):
    fn = "15_png.rf.63c80db965382cdb76c12e3db7f259b1.jpg"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    for ax, (run, name) in zip(axes, [("rgbs_lab_yolo11n-seg_f0_s0", "YOLOv11-n"),
                                      ("rgbs_lab_rfdetr_f0_s0", "RF-DETR-Seg-S")]):
        path, gt, pred, iou, thr, n = masks(run, "closerange", fn)
        print(f"{run} {fn}: thr {thr}, {n} predictions, mask IoU {iou:.2f}")
        overlay(ax, path, gt, pred,
                f"{name} (trained on controlled RGB)\nzero-shot on close-range, mask IoU={iou:.2f}")
    legend(fig, -0.06)
    fig.tight_layout()
    p = os.path.join(out, "Fig5.png")
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_qualitative(a.out)
    fig_domain_shift(a.out)
