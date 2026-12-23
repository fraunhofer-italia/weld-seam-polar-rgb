"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Weld-level K-fold cross-validation datasets for the six-map PolarSens model.

The 67 physical welds of the PolarSens dataset are shuffled once (fixed seed) and
cut into K folds. In fold f the welds of fold f are the test set, VALID welds
drawn from the remaining ones form the validation set (early stopping), and
all other welds are the training set. Every weld is therefore tested exactly
once over the K folds.

Each weld contributes its six maps as independent samples (multi-map) and the
training welds get n_aug augmented copies per map from the full pipeline of
build_multimap_variants.py (variant A_full: same transforms, AoLP values not
corrected, as in the original pipeline). Augmentation is deterministic in
(seed, weld, map, copy) and does not depend on the split, so it is generated
once for all welds in <dest>/pool and the folds only hold symlinks; for the 47
welds of the original training split the pool is identical to A_full.

Output:
  <dest>/pool/{images,labels}
  <dest>/fold<f>/{train,valid,test}/{images,labels} + data.yaml
  <dest>/folds.json   weld ids of every split of every fold

Example:
  python scripts/build_cv_folds.py
"""
import argparse
import json
import os
import random
import shutil
import sys

import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_multimap_variants import (  # noqa: E402
    MAPS, SPLITS, apply, find_image, link, read_label, sample_full, write_label)
import paths  # noqa: E402

K = 5
VALID = 10


def collect_welds(source: str) -> dict:
    """weld id -> split folder of the PolarSens dataset that holds it."""
    where = {}
    for split in SPLITS:
        for f in os.listdir(os.path.join(source, split, "labels")):
            if f.endswith(".txt"):
                where[os.path.splitext(f)[0]] = split
    return where


def build_pool(source: str, dest: str, where: dict, n_aug: int, seed: int) -> None:
    pool = os.path.join(dest, "pool")
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(pool, sub), exist_ok=True)
    n_new = 0
    for sid, split in sorted(where.items(), key=lambda x: int(x[0])):
        label = os.path.join(source, split, "labels", sid + ".txt")
        polys = read_label(label)
        for folder, m in MAPS.items():
            src_img = find_image(os.path.join(source, split, folder), sid)
            link(src_img, os.path.join(pool, "images", f"{sid}_{m}.jpg"))
            shutil.copyfile(label, os.path.join(pool, "labels", f"{sid}_{m}.txt"))
            img = None
            for k in range(n_aug):
                name = f"{sid}_{m}_aug{k}"
                out = os.path.join(pool, "images", name + ".jpg")
                if os.path.exists(out) and os.path.exists(os.path.join(pool, "labels", name + ".txt")):
                    continue
                if img is None:
                    img = cv2.imread(src_img)
                aimg, apolys = apply(img, polys, sample_full(random.Random(f"{seed}/{sid}/{m}/{k}")))
                cv2.imwrite(out, aimg, [cv2.IMWRITE_JPEG_QUALITY, 95])
                write_label(os.path.join(pool, "labels", name + ".txt"), apolys)
                n_new += 1
    print(f"pool: {len(where)} welds, {n_new} augmented files written")


def make_folds(sids: list, seed: int) -> list:
    order = sorted(sids, key=int)
    random.Random(f"cv/{seed}").shuffle(order)
    folds = []
    for f in range(K):
        test = sorted(order[f::K], key=int)
        rest = [s for s in order if s not in test]
        valid = sorted(rest[:VALID], key=int)
        train = sorted(rest[VALID:], key=int)
        folds.append({"train": train, "valid": valid, "test": test})
    return folds


def build_fold(dest: str, f: int, split_ids: dict, n_aug: int) -> None:
    pool = os.path.join(dest, "pool")
    root = os.path.join(dest, f"fold{f}")
    if os.path.isdir(root):
        shutil.rmtree(root)
    for split in SPLITS:
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(root, split, sub))
        for sid in split_ids[split]:
            for m in MAPS.values():
                names = [f"{sid}_{m}"]
                if split == "train":
                    names += [f"{sid}_{m}_aug{k}" for k in range(n_aug)]
                for name in names:
                    link(os.path.join(pool, "images", name + ".jpg"),
                         os.path.join(root, split, "images", name + ".jpg"))
                    shutil.copyfile(os.path.join(pool, "labels", name + ".txt"),
                                    os.path.join(root, split, "labels", name + ".txt"))
    data = dict(path=root, train="train/images", val="valid/images", test="test/images",
                nc=1, names=["Weld"])
    with open(os.path.join(root, "data.yaml"), "w") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
    counts = {s: len(os.listdir(os.path.join(root, s, "images"))) for s in SPLITS}
    print(f"fold{f}: welds {[len(split_ids[s]) for s in SPLITS]}, images {counts}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.path.join(paths.DATA, "polarsens"))
    ap.add_argument("--dest", default=os.path.join(paths.DS, "polarsens_cv"))
    ap.add_argument("--variants", type=int, default=5, help="augmented copies per map and weld")
    ap.add_argument("--seed", type=int, default=0, help="augmentation and fold-assignment seed")
    args = ap.parse_args()
    source, dest = os.path.abspath(args.source), os.path.abspath(args.dest)
    if not os.path.isdir(source):
        sys.exit(f"source not found: {source}")
    where = collect_welds(source)
    build_pool(source, dest, where, args.variants, args.seed)
    folds = make_folds(list(where), args.seed)
    tested = sorted((s for fo in folds for s in fo["test"]), key=int)
    assert tested == sorted(where, key=int), "every weld must be tested exactly once"
    for fo in folds:
        assert not (set(fo["train"]) & set(fo["valid"]) or set(fo["train"]) & set(fo["test"])
                    or set(fo["valid"]) & set(fo["test"]))
    with open(os.path.join(dest, "folds.json"), "w") as fh:
        json.dump({"k": K, "valid": VALID, "seed": args.seed, "folds": folds}, fh, indent=1)
    for f, fo in enumerate(folds):
        build_fold(dest, f, fo, args.variants)


if __name__ == "__main__":
    main()
