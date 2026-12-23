"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Builds the multi-map PolarSens datasets for the AoLP-augmentation control
of the paper. Every map of every weld is an
independent 3-channel YOLO sample sharing the weld's polygon annotation (the
"multi-map" strategy of the paper). Splits are the leakage-free 47/15/5 weld
split of the PolarSens dataset; valid/test hold only the unaugmented originals.

Variants (all share the same random transforms for maps v2..v6, so they
differ ONLY in how the AoLP map, v1 = "images" folder, is treated):

  A_full            all six maps get the full pipeline: our re-implementation
                    of the Roboflow export used in the paper (h/v flip p=0.5,
                    90-degree rotation k in {0,1,2,3}, random crop 0-20 %,
                    rotation +-15 deg, shear +-10 deg). AoLP values are NOT
                    corrected, as in the original submission.
  B_aolp_invariant  maps v2..v6 as in A; the AoLP map only gets transforms
                    that leave the polarization angle unchanged (mod 180 deg):
                    180-degree rotation (p=0.5) and random crop/zoom.
                    Physically valid without knowing the hue convention.
  C_no_aolp         maps v2..v6 as in A; the AoLP map is dropped from train,
                    valid and test.

Variants that need the Camera Explorer hue convention (direction and offset,
measured with aolp_convention.py, stored as JSON; see aolp.py), built with
--only-corrected --convention <json>:

  D_aolp_corrected  maps v2..v6 as in A (symlinked); the AoLP map gets the same
                    random transforms as in A without shear, with the hue
                    corrected for rotations and mirrors (without mirrors if
                    the offset was not measured).
  S_aolp_corr       the AoLP map of D alone (single-map arm).
  T_stokes          one (S0, S1/S0, S2/S0) image per weld, from the intensity, DoLP
                    and AoLP maps transformed together (full pipeline without
                    shear, AoLP corrected); valid/test converted from the
                    originals.

Output: <dest>/<variant>/{train,valid,test}/{images,labels} + data.yaml.
Original images are symlinked, augmented ones written as JPEG q95.

Example:
  python scripts/build_multimap_variants.py --variants 5
  python scripts/build_multimap_variants.py --only-intensity  # replication control
  python scripts/build_multimap_variants.py --only-single     # single-map arms
  python scripts/build_multimap_variants.py --only-corrected  # D, S_aolp_corr, Stokes
      (AoLP convention: configs/aolp_convention.json)
"""
import argparse
import math
import os
import random
import shutil
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aolp  # noqa: E402
import paths  # noqa: E402

SPLITS = ["train", "valid", "test"]
# folder in the PolarSens dataset -> map suffix used in file names (as in the
# multi-map dataset of the paper: {weld}_v1.jpg ... {weld}_v6.jpg)
MAPS = {"images": "v1", "v2": "v2", "v3": "v3", "v4": "v4", "v5": "v5", "v6": "v6"}
AOLP = "v1"
VARIANTS = ["A_full", "B_aolp_invariant", "C_no_aolp"]


# --------------------------------------------------------------------------
# transforms
# --------------------------------------------------------------------------
def sample_full(rng: random.Random) -> dict:
    """Roboflow-like recipe (same order of magnitude as the paper's export)."""
    return dict(
        hflip=rng.random() < 0.5,
        vflip=rng.random() < 0.5,
        rot90=rng.randrange(4),
        crop=rng.uniform(0.0, 0.2),
        crop_pos=(rng.random(), rng.random()),
        angle=rng.uniform(-15.0, 15.0),
        shear=(rng.uniform(-10.0, 10.0), rng.uniform(-10.0, 10.0)),
    )


def sample_invariant(rng: random.Random) -> dict:
    """Only transforms under which AoLP (defined mod 180 deg) is unchanged."""
    return dict(
        hflip=False,
        vflip=False,
        rot90=2 if rng.random() < 0.5 else 0,  # 180-degree rotation
        crop=rng.uniform(0.0, 0.2),
        crop_pos=(rng.random(), rng.random()),
        angle=0.0,
        shear=(0.0, 0.0),
    )


def lossless_step(img: np.ndarray, pts: list, t: dict):
    """Flips and 90-degree rotations: exact on pixels, applied to normalized polygons."""
    if t["hflip"]:
        img = img[:, ::-1]
        pts = [np.column_stack([1.0 - p[:, 0], p[:, 1]]) for p in pts]
    if t["vflip"]:
        img = img[::-1, :]
        pts = [np.column_stack([p[:, 0], 1.0 - p[:, 1]]) for p in pts]
    for _ in range(t["rot90"]):
        # np.rot90 rotates counter-clockwise: (x, y) -> (y, 1 - x) in normalized coords
        img = np.rot90(img)
        pts = [np.column_stack([p[:, 1], 1.0 - p[:, 0]]) for p in pts]
    return np.ascontiguousarray(img), pts


def affine_matrix(t: dict, w: int, h: int) -> np.ndarray:
    """Crop-and-zoom, then rotation and shear about the image center (3x3, pixels)."""
    s = 1.0 - t["crop"]  # kept fraction of each side
    x0 = t["crop_pos"][0] * (1.0 - s) * w
    y0 = t["crop_pos"][1] * (1.0 - s) * h
    crop = np.array([[1 / s, 0, -x0 / s], [0, 1 / s, -y0 / s], [0, 0, 1]], dtype=np.float64)

    cx, cy = w / 2.0, h / 2.0
    to_c = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    back = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
    a = math.radians(t["angle"])
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    shx, shy = (math.tan(math.radians(v)) for v in t["shear"])
    shear = np.array([[1, shx, 0], [shy, 1, 0], [0, 0, 1]], dtype=np.float64)
    return back @ shear @ rot @ to_c @ crop


def apply(img: np.ndarray, polys: list, t: dict):
    img, polys = lossless_step(img, polys, t)
    h, w = img.shape[:2]
    M = affine_matrix(t, w, h)
    img = cv2.warpAffine(img, M[:2], (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)
    out = []
    for p in polys:
        q = np.hstack([p * [w, h], np.ones((len(p), 1))])
        q = (M @ q.T).T[:, :2] / [w, h]
        np.clip(q, 0.0, 1.0, out=q)
        if np.ptp(q[:, 0]) < 1e-4 or np.ptp(q[:, 1]) < 1e-4:
            continue  # weld pushed outside the frame
        out.append(q)
    return img, out


# --------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------
def read_label(path: str) -> list:
    polys = []
    with open(path) as f:
        for line in f:
            v = line.split()
            if len(v) >= 7:
                polys.append(np.array(v[1:], dtype=np.float64).reshape(-1, 2))
    return polys


def write_label(path: str, polys: list) -> None:
    with open(path, "w") as f:
        f.write("\n".join("0 " + " ".join(f"{c:.6f}" for c in p.flatten()) for p in polys))


def link(src: str, dst: str) -> None:
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.realpath(src), dst)


def find_image(folder: str, sid: str) -> str:
    for ext in (".jpg", ".jpeg", ".png"):
        p = os.path.join(folder, sid + ext)
        if os.path.exists(p):
            return p
    sys.exit(f"missing image for weld {sid} in {folder}")


def build(source: str, dest: str, n_aug: int, seed: int) -> None:
    for var in VARIANTS:
        for split in SPLITS:
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(dest, var, split, sub), exist_ok=True)

    for split in SPLITS:
        lbl_dir = os.path.join(source, split, "labels")
        sids = sorted(os.path.splitext(f)[0] for f in os.listdir(lbl_dir) if f.endswith(".txt"))
        n_written = 0
        for sid in sids:
            label = os.path.join(lbl_dir, sid + ".txt")
            polys = read_label(label)
            for folder, m in MAPS.items():
                src_img = find_image(os.path.join(source, split, folder), sid)
                targets = [v for v in VARIANTS if not (v == "C_no_aolp" and m == AOLP)]
                # originals (all splits)
                for var in targets:
                    link(src_img, os.path.join(dest, var, split, "images", f"{sid}_{m}.jpg"))
                    shutil.copyfile(label, os.path.join(dest, var, split, "labels", f"{sid}_{m}.txt"))
                if split != "train":
                    continue
                # augmented copies (train only)
                img = cv2.imread(src_img)
                for k in range(n_aug):
                    t_full = sample_full(random.Random(f"{seed}/{sid}/{m}/{k}"))
                    out_full = apply(img, polys, t_full)
                    name = f"{sid}_{m}_aug{k}"
                    if m == AOLP:
                        t_inv = sample_invariant(random.Random(f"{seed}/{sid}/{m}/{k}/inv"))
                        per_var = {"A_full": out_full, "B_aolp_invariant": apply(img, polys, t_inv)}
                    else:
                        per_var = {"A_full": out_full}
                    for var, (aimg, apolys) in per_var.items():
                        cv2.imwrite(os.path.join(dest, var, split, "images", name + ".jpg"),
                                    aimg, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        write_label(os.path.join(dest, var, split, "labels", name + ".txt"), apolys)
                        n_written += 1
                    if m != AOLP:
                        # maps v2..v6 are identical across variants: link B and C to A
                        for var in ("B_aolp_invariant", "C_no_aolp"):
                            link(os.path.join(dest, "A_full", split, "images", name + ".jpg"),
                                 os.path.join(dest, var, split, "images", name + ".jpg"))
                            shutil.copyfile(os.path.join(dest, "A_full", split, "labels", name + ".txt"),
                                            os.path.join(dest, var, split, "labels", name + ".txt"))
        print(f"{split}: {len(sids)} welds, {n_written} augmented files written")

    for var in VARIANTS:
        root = os.path.join(dest, var)
        data = dict(path=root, train="train/images", val="valid/images", test="test/images",
                    nc=1, names=["Weld"])
        with open(os.path.join(root, "data.yaml"), "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        counts = {s: len(os.listdir(os.path.join(root, s, "images"))) for s in SPLITS}
        print(f"{var}: {counts}")


INTENSITY = "v2"  # folder v2 of the PolarSens dataset = Intensity map (confirmed)
REPLICAS = 6


def build_intensity(source: str, dest: str, n_aug: int, seed: int) -> None:
    """Intensity-only arms for the replication control.

    I1_intensity       the Intensity map alone: originals + n_aug augmented
                       copies per weld. Identical to the v2 files of A_full
                       (same random transforms), so they are symlinked.
    I6_intensity_rep   the Intensity map replicated REPLICAS times per weld,
                       each copy with independent augmentation, so that the
                       number of training images equals the six-map dataset
                       (A_full). Copy 0 is the I1 set; copies 1..5 use new
                       random transforms from the same full pipeline.
    valid/test of both arms contain only the Intensity originals.
    """
    a_root = os.path.join(dest, "A_full")
    if not os.path.isdir(a_root):
        sys.exit("A_full not found: build the A/B/C variants first")
    arms = ["I1_intensity", "I6_intensity_rep"]
    for arm in arms:
        for split in SPLITS:
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(dest, arm, split, sub), exist_ok=True)

    for split in SPLITS:
        lbl_dir = os.path.join(source, split, "labels")
        sids = sorted(os.path.splitext(f)[0] for f in os.listdir(lbl_dir) if f.endswith(".txt"))
        n_new = 0
        for sid in sids:
            label = os.path.join(lbl_dir, sid + ".txt")
            polys = read_label(label)
            src_img = find_image(os.path.join(source, split, INTENSITY), sid)
            # copy 0: original + augmented copies, shared with A_full
            names = [f"{sid}_{INTENSITY}"] + (
                [f"{sid}_{INTENSITY}_aug{k}" for k in range(n_aug)] if split == "train" else [])
            for arm in arms:
                for name in names:
                    link(os.path.join(a_root, split, "images", name + ".jpg"),
                         os.path.join(dest, arm, split, "images", name + ".jpg"))
                    shutil.copyfile(os.path.join(a_root, split, "labels", name + ".txt"),
                                    os.path.join(dest, arm, split, "labels", name + ".txt"))
            if split != "train":
                continue
            # copies 1..REPLICAS-1: repeated original + new augmentations
            img = cv2.imread(src_img)
            arm = "I6_intensity_rep"
            for c in range(1, REPLICAS):
                base = f"{sid}_{INTENSITY}_rep{c}"
                link(src_img, os.path.join(dest, arm, split, "images", base + ".jpg"))
                shutil.copyfile(label, os.path.join(dest, arm, split, "labels", base + ".txt"))
                for k in range(n_aug):
                    t = sample_full(random.Random(f"{seed}/{sid}/{INTENSITY}/{k}/rep{c}"))
                    aimg, apolys = apply(img, polys, t)
                    name = f"{base}_aug{k}"
                    cv2.imwrite(os.path.join(dest, arm, split, "images", name + ".jpg"),
                                aimg, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    write_label(os.path.join(dest, arm, split, "labels", name + ".txt"), apolys)
                    n_new += 1
        print(f"{split}: {len(sids)} welds, {n_new} new augmented intensity files")

    for arm in arms:
        root = os.path.join(dest, arm)
        data = dict(path=root, train="train/images", val="valid/images", test="test/images",
                    nc=1, names=["Weld"])
        with open(os.path.join(root, "data.yaml"), "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        counts = {s: len(os.listdir(os.path.join(root, s, "images"))) for s in SPLITS}
        print(f"{arm}: {counts}")


DOLP = "v4"  # folder v4 of the PolarSens dataset = DoLP (confirmed)
# single-map arms for the within-sensor ablation:
# arm -> (variant the files are taken from, map)
SINGLE = {
    "S_dolp": ("A_full", DOLP),            # DoLP is a scalar: full pipeline is valid
    "S_aolp_inv": ("B_aolp_invariant", AOLP),  # AoLP with angle-preserving transforms only
}


def write_yaml(root: str) -> None:
    data = dict(path=root, train="train/images", val="valid/images", test="test/images",
                nc=1, names=["Weld"])
    with open(os.path.join(root, "data.yaml"), "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    counts = {sp: len(os.listdir(os.path.join(root, sp, "images"))) for sp in SPLITS}
    print(f"{os.path.basename(root)}: {counts}")


def build_single(dest: str, arms: dict = SINGLE) -> None:
    """Single-map arms as subsets of an existing variant (same files, symlinked)."""
    for arm, (variant, m) in arms.items():
        src_root = os.path.join(dest, variant)
        if not os.path.isdir(src_root):
            sys.exit(f"{variant} not found: build the A/B/C variants first")
        for split in SPLITS:
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(dest, arm, split, sub), exist_ok=True)
            for f in sorted(os.listdir(os.path.join(src_root, split, "images"))):
                stem = os.path.splitext(f)[0]
                parts = stem.split("_")
                if len(parts) < 2 or parts[1] != m:
                    continue
                link(os.path.join(src_root, split, "images", f),
                     os.path.join(dest, arm, split, "images", f))
                shutil.copyfile(os.path.join(src_root, split, "labels", stem + ".txt"),
                                os.path.join(dest, arm, split, "labels", stem + ".txt"))
        root = os.path.join(dest, arm)
        data = dict(path=root, train="train/images", val="valid/images", test="test/images",
                    nc=1, names=["Weld"])
        with open(os.path.join(root, "data.yaml"), "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
        counts = {sp: len(os.listdir(os.path.join(root, sp, "images"))) for sp in SPLITS}
        print(f"{arm}: {counts}")


def no_shear(t: dict) -> dict:
    return dict(t, shear=(0.0, 0.0))


def aolp_safe(t: dict, conv: "aolp.Convention") -> dict:
    """Transform t made applicable to the AoLP: no shear, and no mirror when
    the hue offset was not measured (rotations need the direction only)."""
    t = no_shear(t)
    return t if conv.offset_deg is not None else dict(t, hflip=False, vflip=False)


def build_corrected(source: str, dest: str, n_aug: int, seed: int, conv: "aolp.Convention",
                    limit: int = 0) -> None:
    """D_aolp_corrected, S_aolp_corr and T_stokes (need the hue convention)."""
    a_root = os.path.join(dest, "A_full")
    if not os.path.isdir(a_root):
        sys.exit("A_full not found: build the A/B/C variants first")
    D, T = "D_aolp_corrected", "T_stokes"
    for var in (D, T):
        for split in SPLITS:
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(dest, var, split, sub), exist_ok=True)
    q = [cv2.IMWRITE_JPEG_QUALITY, 95]

    for split in SPLITS:
        lbl_dir = os.path.join(source, split, "labels")
        sids = sorted(os.path.splitext(f)[0] for f in os.listdir(lbl_dir) if f.endswith(".txt"))
        if limit:
            sids = sids[:limit]
        for sid in sids:
            label = os.path.join(lbl_dir, sid + ".txt")
            polys = read_label(label)
            # ---- D: maps v2..v6 (originals and augmented) are those of A
            for m in MAPS.values():
                if m == AOLP:
                    continue
                names = [f"{sid}_{m}"] + ([f"{sid}_{m}_aug{k}" for k in range(n_aug)]
                                          if split == "train" else [])
                for name in names:
                    link(os.path.join(a_root, split, "images", name + ".jpg"),
                         os.path.join(dest, D, split, "images", name + ".jpg"))
                    shutil.copyfile(os.path.join(a_root, split, "labels", name + ".txt"),
                                    os.path.join(dest, D, split, "labels", name + ".txt"))
            # ---- D: AoLP original + corrected augmented copies
            src_aolp = find_image(os.path.join(source, split, "images"), sid)
            link(src_aolp, os.path.join(dest, D, split, "images", f"{sid}_{AOLP}.jpg"))
            shutil.copyfile(label, os.path.join(dest, D, split, "labels", f"{sid}_{AOLP}.txt"))
            img_a = cv2.imread(src_aolp)
            if split == "train":
                for k in range(n_aug):
                    # same random draw as the AoLP map of A_full, shear removed
                    t = aolp_safe(sample_full(random.Random(f"{seed}/{sid}/{AOLP}/{k}")), conv)
                    aimg, apolys = aolp.transform_aolp(img_a, polys, t, conv, apply)
                    name = f"{sid}_{AOLP}_aug{k}"
                    cv2.imwrite(os.path.join(dest, D, split, "images", name + ".jpg"), aimg, q)
                    write_label(os.path.join(dest, D, split, "labels", name + ".txt"), apolys)
            # ---- T: Stokes image of the original, then augmented copies
            inten = cv2.imread(find_image(os.path.join(source, split, INTENSITY), sid), cv2.IMREAD_GRAYSCALE)
            dolp = cv2.imread(find_image(os.path.join(source, split, DOLP), sid), cv2.IMREAD_GRAYSCALE)
            name = f"{sid}_stokes"
            cv2.imwrite(os.path.join(dest, T, split, "images", name + ".jpg"),
                        aolp.stokes_image(inten, dolp, img_a, conv), q)
            shutil.copyfile(label, os.path.join(dest, T, split, "labels", name + ".txt"))
            if split != "train":
                continue
            for k in range(n_aug):
                t = aolp_safe(sample_full(random.Random(f"{seed}/{sid}/stokes/{k}")), conv)
                i2, tpolys = apply(inten, polys, t)
                d2, _ = apply(dolp, polys, t)
                a2, _ = aolp.transform_aolp(img_a, polys, t, conv, apply)
                name = f"{sid}_stokes_aug{k}"
                cv2.imwrite(os.path.join(dest, T, split, "images", name + ".jpg"),
                            aolp.stokes_image(i2, d2, a2, conv), q)
                write_label(os.path.join(dest, T, split, "labels", name + ".txt"), tpolys)
        print(f"{split}: {len(sids)} welds done")
    for var in (D, T):
        write_yaml(os.path.join(dest, var))
    build_single(dest, {"S_aolp_corr": (D, AOLP)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.path.join(paths.DATA, "polarsens"))
    ap.add_argument("--dest", default=os.path.join(paths.DS, "polarsens_variants"))
    ap.add_argument("--variants", type=int, default=5, help="augmented copies per map and weld")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-intensity", action="store_true",
                    help="build only the intensity arms (A/B/C must already exist)")
    ap.add_argument("--only-single", action="store_true",
                    help="build only the single-map DoLP/AoLP arms (A/B must already exist)")
    ap.add_argument("--only-corrected", action="store_true",
                    help="build only D_aolp_corrected, S_aolp_corr and T_stokes (A must exist)")
    ap.add_argument("--convention", default=os.path.join(paths.CONFIGS, "aolp_convention.json"),
                    help="measured AoLP hue convention (needed by --only-corrected)")
    ap.add_argument("--limit", type=int, default=0, help="first N welds per split only (dry runs)")
    args = ap.parse_args()
    if not os.path.isdir(args.source):
        sys.exit(f"source not found: {args.source}")
    source, dest = os.path.abspath(args.source), os.path.abspath(args.dest)
    if args.only_corrected:
        if not args.convention:
            sys.exit("--only-corrected needs --convention <json>")
        conv = aolp.load_convention(args.convention)
        print(f"AoLP convention: direction {conv.direction:+d}, offset "
              + ("not measured (no mirrors; Stokes frame rotated by a fixed unknown angle)"
                 if conv.offset_deg is None else f"{conv.offset_deg:.2f} deg"))
        build_corrected(source, dest, args.variants, args.seed, conv, args.limit)
        return
    if args.only_single:
        build_single(dest)
        return
    if not args.only_intensity:
        build(source, dest, args.variants, args.seed)
    build_intensity(source, dest, args.variants, args.seed)
    build_single(dest)


if __name__ == "__main__":
    main()
