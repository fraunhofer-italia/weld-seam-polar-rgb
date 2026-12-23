"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Rebuilds the RGB splits by physical specimen / group of overlapping shots
The original image-level splits put near-identical shots of the same welds in
train and test.

Grouping (JSON: a list of lists of photo keys, the key being the file name
before "_png", e.g. "10-1-"; or {"groups": [...], "buffer_pairs": [[a, b], ...]}
where buffer pairs are photos of different groups that partly overlap: when
one is in the test split of a fold, the other is left out of that fold's
train and valid splits):
  controlled RGB  one list per specimen (3 specimens) -> leave-one-specimen-out
  industrial RGB  groups of overlapping shots found by feature matching and
                  checked by eye
                  -> K folds balanced by image count
Every image is in the test split of exactly one fold.

Validation split (checkpoint selection only), taken from the training groups
of each fold, about VALID_FRAC of the training images:
  many training groups (>= 4): whole groups
  few training groups (specimens): the last shots of each training specimen in
                  acquisition order (contiguous block). Neighbouring shots of
                  the same specimen may remain in train: this only affects
                  checkpoint selection, never the test split.

Output <dest>/<dataset>/fold<k>/
  paper/        YOLO layout, training set built with the paper's recipe (the
                Roboflow v1 export, README.roboflow.txt): VERSIONS versions per
                source image, the original plus VERSIONS-1 augmented copies with
                h/v flip p=0.5, 90-degree rotation, crop 0-20 %, rotation +-15 deg,
                shear +-10 deg, brightness +-15 %, exposure +-10 %; as in the
                export, portrait results of a 90-degree rotation are fitted
                into the landscape canvas
  paper_coco/   the same images in the Roboflow COCO layout (transformers)
  matched/      original + geometric copies only (no photometric change),
                about TARGET training images as the six-map PolarSens set
<dest>/<dataset>/folds.json  assignment of every photo to test/valid/train per fold

Example:
  python scripts/build_rgb_splits.py --dataset lab
  python scripts/build_rgb_splits.py --dataset industrial
The groups are read from <data>/<set>/folds.json (keys "groups" and
"buffer_pairs"), which also lists the resulting split of every fold.
"""
import argparse
import glob
import json
import math
import os
import random
import re
import shutil
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_multimap_variants import (  # noqa: E402
    SPLITS, apply, link, read_label, sample_full, write_label)
import paths  # noqa: E402

ORIGINALS = {"lab": "rgb_controlled", "industrial": "rgb_industrial"}
VERSIONS = {"lab": 10, "industrial": 5}   # versions per training photo, as in the original export
TARGET = 1692                              # A_full: 47 welds x 6 maps x 6
VALID_FRAC = 0.20
K = 3


# --------------------------------------------------------------------------
def key_of(fname: str) -> str:
    return os.path.basename(fname).split("_png")[0].split("_jpg")[0]


def shot_order(k: str):
    """Acquisition order: number, then the second round ("-1-")."""
    m = re.match(r"(\d+)(.*)", k)
    return (int(m.group(1)), m.group(2)) if m else (10 ** 9, k)


def collect(orig_root: str) -> dict:
    """key -> (image path, label path): <root>/images or <root>/<split>/images."""
    out = {}
    for img in sorted(glob.glob(os.path.join(orig_root, "images", "*"))
                      + glob.glob(os.path.join(orig_root, "*", "images", "*"))):
        k = key_of(img)
        lbl = os.path.join(os.path.dirname(os.path.dirname(img)), "labels",
                           os.path.splitext(os.path.basename(img))[0] + ".txt")
        if k in out:
            sys.exit(f"duplicate photo key {k}")
        out[k] = (img, lbl)
    return out


def assign_folds(groups: list, k: int) -> list:
    """Group indices per fold: one group per fold if there are k groups,
    otherwise largest-first into the fold with fewest images (deterministic)."""
    if len(groups) == k:
        return [[i] for i in range(k)]
    folds, sizes = [[] for _ in range(k)], [0] * k
    for i in sorted(range(len(groups)), key=lambda i: (-len(groups[i]), shot_order(groups[i][0]))):
        f = min(range(k), key=lambda j: (sizes[j], j))
        folds[f].append(i)
        sizes[f] += len(groups[i])
    return folds


def pick_valid(groups: list, train_idx: list, fold: int) -> set:
    n_train = sum(len(groups[i]) for i in train_idx)
    target = max(1, round(VALID_FRAC * n_train))
    if len(train_idx) >= 4:
        order = list(train_idx)
        random.Random(f"valid/{fold}").shuffle(order)
        chosen, n = set(), 0
        for i in order:
            if n >= target:
                break
            if n + len(groups[i]) <= 1.5 * target:
                chosen |= set(groups[i])
                n += len(groups[i])
        return chosen
    chosen = set()
    for i in train_idx:
        keys = sorted(groups[i], key=shot_order)
        m = max(1, round(VALID_FRAC * len(keys)))
        chosen |= set(keys[-m:])
    return chosen


# --------------------------------------------------------------------------
def photometric(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Brightness +-15 % (additive) and exposure +-10 % (multiplicative),
    a re-implementation of the Roboflow options of the paper's export."""
    b, e = rng.uniform(-0.15, 0.15), rng.uniform(-0.10, 0.10)
    out = (img.astype(np.float32) + 255.0 * b) * (1.0 + e)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def fit_canvas(img: np.ndarray, polys: list, w0: int, h0: int):
    """As the Roboflow export: an image turned to portrait by a 90-degree
    rotation is scaled to fit the original landscape canvas and padded (black)."""
    h, w = img.shape[:2]
    if (w, h) == (w0, h0):
        return img, polys
    s = min(w0 / w, h0 / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    px, py = (w0 - nw) // 2, (h0 - nh) // 2
    canvas = np.zeros((h0, w0) + img.shape[2:], img.dtype)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    polys = [np.column_stack([(p[:, 0] * nw + px) / w0, (p[:, 1] * nh + py) / h0]) for p in polys]
    return canvas, polys


def polygon_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def to_coco(yolo_split: str, coco_split: str) -> None:
    """Roboflow-style COCO split: images next to _annotations.coco.json."""
    os.makedirs(coco_split, exist_ok=True)
    images, anns = [], []
    for i, f in enumerate(sorted(os.listdir(os.path.join(yolo_split, "images"))), 1):
        src = os.path.join(yolo_split, "images", f)
        link(src, os.path.join(coco_split, f))
        h, w = cv2.imread(src, cv2.IMREAD_UNCHANGED).shape[:2]
        images.append({"id": i, "file_name": f, "width": w, "height": h})
        for p in read_label(os.path.join(yolo_split, "labels", os.path.splitext(f)[0] + ".txt")):
            q = p * [w, h]
            x0, y0 = q.min(0)
            x1, y1 = q.max(0)
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1,
                         "segmentation": [q.flatten().round(2).tolist()],
                         "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                         "area": polygon_area(q), "iscrowd": 0})
    coco = {"info": {"description": "build_rgb_splits.py"}, "licenses": [],
            "categories": [{"id": 1, "name": "Weld", "supercategory": "none"}],
            "images": images, "annotations": anns}
    with open(os.path.join(coco_split, "_annotations.coco.json"), "w") as f:
        json.dump(coco, f)


def write_yaml(root: str) -> None:
    data = dict(path=root, train="train/images", val="valid/images", test="test/images",
                nc=1, names=["Weld"])
    with open(os.path.join(root, "data.yaml"), "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def build_variant(root: str, photos: dict, split_of: dict, n_copies: int, seed: int,
                  photometric_on: bool, tag: str) -> dict:
    for sp in SPLITS:
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(root, sp, sub), exist_ok=True)
    for k, sp in sorted(split_of.items(), key=lambda x: shot_order(x[0])):
        img_p, lbl_p = photos[k]
        name = f"{k}_png"
        link(img_p, os.path.join(root, sp, "images", name + ".jpg"))
        shutil.copyfile(lbl_p, os.path.join(root, sp, "labels", name + ".txt"))
        if sp != "train" or n_copies == 0:
            continue
        img, polys = cv2.imread(img_p), read_label(lbl_p)
        for c in range(n_copies):
            rng = random.Random(f"{seed}/{k}/{tag}/{c}")
            aimg, apolys = apply(img, polys, sample_full(rng))
            if photometric_on:  # paper recipe: Roboflow canvas and photometric changes
                aimg, apolys = fit_canvas(aimg, apolys, img.shape[1], img.shape[0])
                aimg = photometric(aimg, rng)
            cv2.imwrite(os.path.join(root, sp, "images", f"{name}_aug{c}.jpg"), aimg,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            write_label(os.path.join(root, sp, "labels", f"{name}_aug{c}.txt"), apolys)
    write_yaml(root)
    return {sp: len(os.listdir(os.path.join(root, sp, "images"))) for sp in SPLITS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(ORIGINALS))
    ap.add_argument("--groups", help="JSON list of lists of photo keys (default <data>/<set>/folds.json)")
    ap.add_argument("--originals", default=paths.DATA)
    ap.add_argument("--dest", default=os.path.join(paths.DS, "rgb_split"))
    ap.add_argument("--folds", type=int, default=K)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="only print the split")
    args = ap.parse_args()

    photos = collect(os.path.join(args.originals, ORIGINALS[args.dataset]))
    groups_file = args.groups or os.path.join(args.originals, ORIGINALS[args.dataset], "folds.json")
    spec = json.load(open(os.path.expanduser(groups_file)))
    if isinstance(spec, dict):
        groups, buffer_pairs = spec["groups"], spec.get("buffer_pairs", [])
    else:
        groups, buffer_pairs = spec, []
    groups = [[str(k) for k in g] for g in groups]
    buffer_pairs = [(str(a), str(b)) for a, b in buffer_pairs]
    flat = [k for g in groups for k in g]
    if any(k not in photos for p in buffer_pairs for k in p):
        sys.exit(f"unknown photo in buffer_pairs: {buffer_pairs}")
    missing, extra = set(photos) - set(flat), set(flat) - set(photos)
    dup = {k for k in flat if flat.count(k) > 1}
    if missing or extra or dup:
        sys.exit(f"groups do not match the photos: missing {sorted(missing)}, "
                 f"unknown {sorted(extra)}, repeated {sorted(dup)}")

    folds = assign_folds(groups, args.folds)
    plan = {}
    for f, test_idx in enumerate(folds):
        train_idx = [i for i in range(len(groups)) if i not in test_idx]
        valid = pick_valid(groups, train_idx, f)
        split_of = {}
        for i, g in enumerate(groups):
            for k in g:
                split_of[k] = "test" if i in test_idx else ("valid" if k in valid else "train")
        dropped = sorted({b if split_of[a] == "test" else a for a, b in buffer_pairs
                          if (split_of[a] == "test") != (split_of[b] == "test")}, key=shot_order)
        for k in dropped:
            del split_of[k]
        plan[f] = split_of
        n = {sp: sum(v == sp for v in split_of.values()) for sp in SPLITS}
        print(f"fold {f}: test groups {test_idx} | train {n['train']}  valid {n['valid']}  test {n['test']}"
              + (f"  | left out (buffer): {dropped}" if dropped else ""))
        assert not ({k for k, v in split_of.items() if v == "test"} &
                    {k for k, v in split_of.items() if v != "test"})
    if args.dry_run:
        return

    base = os.path.join(args.dest, args.dataset)
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, "folds.json"), "w") as fh:
        json.dump({"groups": groups, "buffer_pairs": buffer_pairs, "test_groups_per_fold": folds,
                   "split_per_fold": {str(f): s for f, s in plan.items()}}, fh, indent=1)
    v = VERSIONS[args.dataset]
    for f, split_of in plan.items():
        root = os.path.join(base, f"fold{f}")
        n_train = sum(s == "train" for s in split_of.values())
        c = build_variant(os.path.join(root, "paper"), photos, split_of, v - 1, args.seed, True, "paper")
        for sp in SPLITS:
            to_coco(os.path.join(root, "paper", sp), os.path.join(root, "paper_coco", sp))
        n_m = max(0, round(TARGET / n_train) - 1)
        m = build_variant(os.path.join(root, "matched"), photos, split_of, n_m, args.seed, False, "matched")
        print(f"fold {f}: paper {c} | matched {m} ({n_m} copies per training photo)")


if __name__ == "__main__":
    main()
