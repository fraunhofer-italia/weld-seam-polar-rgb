"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Convert a YOLO-seg dataset (train/valid/test with images/ + labels/) to COCO
instance-segmentation format, one directory per split with image symlinks and
a _annotations.coco.json (roboflow-style layout, as expected by RF-DETR and
loadable by HuggingFace for Mask2Former).
"""
import argparse
import json
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

SPLITS = ["train", "valid", "test"]


def polygon_area(xs, ys):
    """Shoelace formula."""
    n = len(xs)
    return abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n))) / 2.0


def convert_split(source_root: str, dest_root: str, split: str) -> dict:
    img_dir = os.path.join(source_root, split, "images")
    label_dir = os.path.join(source_root, split, "labels")
    out_dir = os.path.join(dest_root, split)
    os.makedirs(out_dir, exist_ok=True)

    coco = {
        "info": {"description": f"polarsens weld dataset ({split}), converted from YOLO-seg"},
        "licenses": [],
        "categories": [{"id": 1, "name": "Weld", "supercategory": "none"}],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    for img_id, fname in enumerate(sorted(os.listdir(img_dir)), start=1):
        src_img = os.path.join(img_dir, fname)
        with Image.open(src_img) as im:
            w, h = im.size

        dst_img = os.path.join(out_dir, fname)
        if os.path.islink(dst_img) or os.path.exists(dst_img):
            os.remove(dst_img)
        os.symlink(os.path.realpath(src_img), dst_img)

        coco["images"].append({"id": img_id, "file_name": fname, "width": w, "height": h})

        label_path = os.path.join(label_dir, os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(label_path):
            continue
        with open(label_path) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 7:
                    continue
                coords = [float(v) for v in parts[1:]]
                xs = [x * w for x in coords[0::2]]
                ys = [y * h for y in coords[1::2]]
                seg = [v for xy in zip(xs, ys) for v in xy]
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "segmentation": [seg],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "area": polygon_area(xs, ys),
                    "iscrowd": 0,
                })
                ann_id += 1

    with open(os.path.join(out_dir, "_annotations.coco.json"), "w") as f:
        json.dump(coco, f)
    return {"images": len(coco["images"]), "annotations": len(coco["annotations"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=os.path.join(paths.DATA, "polarsens_roboflow_augmented"))
    parser.add_argument("--dest", default=os.path.join(paths.DS, "polarsens_roboflow_augmented_coco"))
    args = parser.parse_args()

    source_root = os.path.abspath(os.path.expanduser(args.source))
    dest_root = os.path.abspath(os.path.expanduser(args.dest))
    if not os.path.isdir(source_root):
        sys.exit(f"Source dataset not found: {source_root}")

    for split in SPLITS:
        stats = convert_split(source_root, dest_root, split)
        print(f"{split}: {stats['images']} images, {stats['annotations']} annotations")


if __name__ == "__main__":
    main()
