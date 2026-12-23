"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Metrics of the evaluation, computed from prediction caches
written by predict.py. CPU only; needs cv2.ximgproc (opencv-contrib-python)
for skeleton thinning.

Definitions (fixed before any result was looked at)
  mAP            pycocotools COCOeval, segm, all predictions >= 0.01 (paper protocol).
  operating pt   confidence threshold maximising F1 on the validation split,
                 applied unchanged to test. Matching: greedy by score, mask IoU >= 0.5,
                 one-to-one. Reported: precision, recall, F1, false positives per image.
  Boundary IoU   Cheng et al. 2021, on the per-image union of GT masks vs the union of
                 predictions >= operating threshold; boundary band width
                 d = 2 % of the image diagonal; mean over images.
  seam geometry  centerlines = Zhang-Suen thinning of the same union masks.
                 Centerline error: distance from each predicted-centerline pixel lying in
                 the GT mask to the GT centerline, and from each GT-centerline pixel lying
                 in the predicted mask to the predicted centerline (localisation of the
                 seams that were found); mean and 95th percentile over the split, pixels at
                 native resolution. Coverage: fraction of GT centerline pixels lying inside
                 the predicted mask (captures missed seam length).
  per-weld fusion  (multi-map PolarSens) the six maps of a weld are merged: per map,
                 union of predictions >= FUSE_CONF; pixel kept when at least
                 floor(n/2)+1 of the n maps agree (4 of 6, 3 of 5); fused instances =
                 connected components; score = mean confidence of the per-map
                 predictions overlapping the component. One sample per weld.
  bootstrap      two-level: each replicate draws one training seed, then resamples the
                 test units (welds or images) with replacement; 95 % percentile interval.
"""
import contextlib
import io
import os
import random
import sys

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_name  # noqa: E402

FUSE_CONF = 0.5
BIOU_DILATION = 0.02
IOU_MATCH = 0.5


# ---------------------------------------------------------------- masks
def _rle(seg, h, w):
    if isinstance(seg, list):
        return mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    if isinstance(seg, dict) and isinstance(seg.get("counts"), list):
        return mask_utils.frPyObjects(seg, h, w)
    s = dict(seg)
    if isinstance(s["counts"], str):
        s["counts"] = s["counts"].encode()
    return s


def decode(seg, h, w) -> np.ndarray:
    return mask_utils.decode(_rle(seg, h, w)).astype(bool)


def index(gt: dict, preds: list):
    imgs = {im["id"]: im for im in gt["images"]}
    g, p = {i: [] for i in imgs}, {i: [] for i in imgs}
    for a in gt["annotations"]:
        g[a["image_id"]].append(a)
    for r in preds:
        if r.get("segmentation"):
            p[r["image_id"]].append(r)
    return imgs, g, p


def subset(gt: dict, preds: list, keep) -> tuple:
    """gt/preds restricted to images whose file name satisfies keep(file_name)."""
    ids = {im["id"] for im in gt["images"] if keep(im["file_name"])}
    return ({"images": [im for im in gt["images"] if im["id"] in ids],
             "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
             "categories": gt["categories"]},
            [r for r in preds if r["image_id"] in ids])


# ---------------------------------------------------------------- mAP
def coco_map(gt: dict, preds: list) -> dict:
    preds = [r for r in preds if r.get("segmentation")]
    if not preds or not gt["annotations"]:
        return {"mAP50": 0.0, "mAP50_95": 0.0}
    coco = COCO()
    coco.dataset = {k: gt[k] for k in ("images", "annotations", "categories")}
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        dt = coco.loadRes(preds)
        ev = COCOeval(coco, dt, "segm")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {"mAP50": float(ev.stats[1]), "mAP50_95": float(ev.stats[0])}


# ---------------------------------------------------------------- operating point
def _match_counts(gt, preds, thr):
    imgs, g, p = index(gt, preds)
    tp = fp = fn = 0
    for i, im in imgs.items():
        h, w = im["height"], im["width"]
        dets = sorted((r for r in p[i] if r["score"] >= thr), key=lambda r: -r["score"])
        if not g[i]:
            fp += len(dets)
            continue
        if not dets:
            fn += len(g[i])
            continue
        G = [_rle(a["segmentation"], h, w) for a in g[i]]
        D = [_rle(r["segmentation"], h, w) for r in dets]
        iou = mask_utils.iou(D, G, [0] * len(G))
        used = set()
        for d in range(len(D)):
            cand = [(iou[d, j], j) for j in range(len(G)) if j not in used and iou[d, j] >= IOU_MATCH]
            if cand:
                used.add(max(cand)[1])
                tp += 1
            else:
                fp += 1
        fn += len(G) - len(used)
    return tp, fp, fn, len(imgs)


def prf(gt, preds, thr) -> dict:
    tp, fp, fn, n = _match_counts(gt, preds, thr)
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"thr": thr, "precision": P, "recall": R, "F1": F, "FP_per_image": fp / max(n, 1)}


def select_threshold(gt_val, preds_val, grid=np.round(np.arange(0.05, 0.96, 0.05), 2)) -> float:
    best = max(((prf(gt_val, preds_val, t)["F1"], -t) for t in grid))
    return -best[1]


# ---------------------------------------------------------------- union-mask metrics
def union_masks(gt, preds, thr):
    imgs, g, p = index(gt, preds)
    for i, im in imgs.items():
        h, w = im["height"], im["width"]
        G = np.zeros((h, w), bool)
        for a in g[i]:
            G |= decode(a["segmentation"], h, w)
        P = np.zeros((h, w), bool)
        for r in p[i]:
            if r["score"] >= thr:
                P |= decode(r["segmentation"], h, w)
        yield im, G, P


def _band(m, d):
    m8 = m.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    return m & ~cv2.erode(m8, k).astype(bool)


def boundary_iou(G, P, h, w):
    d = max(1, int(round(BIOU_DILATION * np.hypot(h, w))))
    gb, pb = _band(G, d), _band(P, d)
    union = (gb | pb).sum()
    return float((gb & pb).sum() / union) if union else 1.0


def _zhang_suen(img: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a binary image (bool), vectorised."""
    I = np.pad(img.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P2, P3, P4 = I[:-2, 1:-1], I[:-2, 2:], I[1:-1, 2:]
            P5, P6, P7 = I[2:, 2:], I[2:, 1:-1], I[2:, :-2]
            P8, P9 = I[1:-1, :-2], I[:-2, :-2]
            nb = [P2, P3, P4, P5, P6, P7, P8, P9]
            B = sum(n.astype(np.int32) for n in nb)
            A = sum(((nb[k] == 0) & (nb[(k + 1) % 8] == 1)).astype(np.int32) for k in range(8))
            if step == 0:
                c = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                c = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            rm = (I[1:-1, 1:-1] == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if rm.any():
                I[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            return I[1:-1, 1:-1].astype(bool)


def _skeleton(m):
    """Centerline of a mask, thinned inside its bounding box for speed."""
    if not m.any():
        return m
    ys, xs = np.where(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    out = np.zeros_like(m)
    out[y0:y1, x0:x1] = _zhang_suen(m[y0:y1, x0:x1])
    return out


def geometry(G, P):
    """(list of symmetric centerline distances, covered GT-centerline px, GT-centerline px)"""
    sg, sp = _skeleton(G), _skeleton(P)
    if not sg.any():
        return [], 0, 0
    cover = int((sg & P).sum())
    if not sp.any():
        return [], cover, int(sg.sum())
    dt_g = cv2.distanceTransform((~sg).astype(np.uint8), cv2.DIST_L2, 5)
    dt_p = cv2.distanceTransform((~sp).astype(np.uint8), cv2.DIST_L2, 5)
    # only where prediction and GT overlap: misses and false alarms are measured
    # by coverage, recall and FP/image, not by this localisation error
    d = list(dt_g[sp & G]) + list(dt_p[sg & P])
    return d, cover, int(sg.sum())


def mask_metrics(gt, preds, thr) -> dict:
    biou, dists, cov, tot = [], [], 0, 0
    for im, G, P in union_masks(gt, preds, thr):
        biou.append(boundary_iou(G, P, im["height"], im["width"]))
        d, c, t = geometry(G, P)
        dists += d
        cov += c
        tot += t
    return {"boundary_IoU": float(np.mean(biou)) if biou else 0.0,
            "centerline_mean_px": float(np.mean(dists)) if dists else float("nan"),
            "centerline_p95_px": float(np.percentile(dists, 95)) if dists else float("nan"),
            "coverage": cov / tot if tot else 0.0}


# ---------------------------------------------------------------- per-weld fusion
def fuse_welds(gt, preds, maps=None, conf=FUSE_CONF):
    """Merge the maps of each weld into one prediction (see module docstring).
    maps: map indices to use (None = all present). Returns (gt_fused, preds_fused)."""
    imgs, g, p = index(gt, preds)
    welds = {}
    for i, im in imgs.items():
        unit, m = parse_name(im["file_name"])
        if m is None:
            raise ValueError(f"not a multi-map image name: {im['file_name']}")
        if maps is None or m in maps:
            welds.setdefault(unit, {})[m] = i
    images, anns, out = [], [], []
    for wid, (unit, per_map) in enumerate(sorted(welds.items()), 1):
        ref = imgs[next(iter(per_map.values()))]
        h, w = ref["height"], ref["width"]
        images.append({"id": wid, "file_name": f"{unit}_fused", "width": w, "height": h})
        for a in g[ref["id"]]:
            anns.append(dict(a, id=len(anns) + 1, image_id=wid))
        need = len(per_map) // 2 + 1
        votes = np.zeros((h, w), np.uint8)
        inst = []
        for m, i in per_map.items():
            U = np.zeros((h, w), bool)
            for r in p[i]:
                if r["score"] >= conf:
                    M = decode(r["segmentation"], h, w)
                    U |= M
                    inst.append((M, r["score"]))
            votes += U
        fused = (votes >= need).astype(np.uint8)
        n, lab = cv2.connectedComponents(fused)
        for c in range(1, n):
            C = lab == c
            scores = [s for M, s in inst if (M & C).any()]
            ys, xs = np.where(C)
            rle = mask_utils.encode(np.asfortranarray(C.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode()
            out.append({"image_id": wid, "category_id": 1, "score": float(np.mean(scores)),
                        "segmentation": rle,
                        "bbox": [float(xs.min()), float(ys.min()),
                                 float(xs.max() - xs.min()), float(ys.max() - ys.min())]})
    return {"images": images, "annotations": anns, "categories": gt["categories"]}, out


# ---------------------------------------------------------------- bootstrap
def merge(parts):
    """Concatenate (gt, preds) pairs, e.g. the test folds of a cross-validation
    (every image appears in exactly one fold); image and annotation ids renumbered."""
    images, anns, out, seen = [], [], [], set()
    for gt, preds in parts:
        imgs, g, p = index(gt, preds)
        for old in sorted(imgs):
            if imgs[old]["file_name"] in seen:
                raise ValueError(f"image in more than one fold: {imgs[old]['file_name']}")
            seen.add(imgs[old]["file_name"])
            new = len(images) + 1
            images.append(dict(imgs[old], id=new))
            anns += [dict(a, id=len(anns) + k + 1, image_id=new) for k, a in enumerate(g[old])]
            out += [dict(r, image_id=new) for r in p[old]]
    return {"images": images, "annotations": anns, "categories": parts[0][0]["categories"]}, out


def resample(gt, preds, units):
    """gt/preds rebuilt from a list of image ids (with repetitions), new ids."""
    imgs, g, p = index(gt, preds)
    images, anns, out = [], [], []
    for new, old in enumerate(units, 1):
        images.append(dict(imgs[old], id=new))
        anns += [dict(a, id=len(anns) + k + 1, image_id=new) for k, a in enumerate(g[old])]
        out += [dict(r, image_id=new) for r in p[old]]
    return {"images": images, "annotations": anns, "categories": gt["categories"]}, out


def bootstrap(per_seed, metric, B=2000, seed=0):
    """per_seed: list of (gt, preds) with one image per test unit (fuse first for
    multi-map). metric(gt, preds) -> float. Returns (point estimate = mean over
    seeds, 2.5 %, 97.5 %)."""
    rng = random.Random(seed)
    point = float(np.mean([metric(g, p) for g, p in per_seed]))
    vals = []
    for _ in range(B):
        g, p = per_seed[rng.randrange(len(per_seed))]
        ids = [im["id"] for im in g["images"]]
        vals.append(metric(*resample(g, p, [rng.choice(ids) for _ in ids])))
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
