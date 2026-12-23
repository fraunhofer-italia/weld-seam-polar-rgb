"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Shared helpers of the evaluation (no torch, no model code):
ground truth in COCO form from either layout, file-name parsing, prediction
cache I/O. Used by predict.py and metrics.py.
"""
import json
import os
import re

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png")
MAP_RE = re.compile(r"^(?P<unit>.+?)_v(?P<map>\d)(?:\.|$)")


def parse_name(file_name: str):
    """(unit, map) from an image name. PolarSens maps are '<weld>_v<k>.jpg', so
    unit is the physical weld and map is k; any other name is its own unit."""
    stem = os.path.splitext(os.path.basename(file_name))[0]
    m = MAP_RE.match(os.path.basename(file_name))
    if m:
        return m.group("unit"), int(m.group("map"))
    return stem, None


def yolo_split_to_coco(split_dir: str) -> dict:
    """COCO ground truth from a YOLO-seg split (<split>/images, <split>/labels)."""
    img_dir, lbl_dir = os.path.join(split_dir, "images"), os.path.join(split_dir, "labels")
    images, anns = [], []
    for i, f in enumerate(sorted(x for x in os.listdir(img_dir) if x.lower().endswith(IMG_EXT)), 1):
        h, w = cv2.imread(os.path.join(img_dir, f), cv2.IMREAD_UNCHANGED).shape[:2]
        images.append({"id": i, "file_name": f, "width": w, "height": h})
        lbl = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
        if not os.path.exists(lbl):
            continue
        for line in open(lbl).read().splitlines():
            v = np.array(line.split()[1:], float).reshape(-1, 2) * [w, h]
            if len(v) < 3:
                continue
            x0, y0 = v.min(0)
            x1, y1 = v.max(0)
            area = float(cv2.contourArea(v.astype(np.float32)))
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1,
                         "segmentation": [v.flatten().tolist()], "area": area,
                         "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                         "iscrowd": 0})
    return {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "Weld"}]}


def load_split(split_dir: str):
    """(gt_dict, image_dir) for a COCO split dir or a YOLO split dir."""
    split_dir = os.path.abspath(os.path.expanduser(split_dir))
    coco_json = os.path.join(split_dir, "_annotations.coco.json")
    if os.path.exists(coco_json):
        gt = json.load(open(coco_json))
        # Roboflow COCO exports carry a dummy supercategory with id 0
        gt["categories"] = [c for c in gt["categories"] if c["id"] == 1] or gt["categories"]
        return gt, split_dir
    return yolo_split_to_coco(split_dir), os.path.join(split_dir, "images")


def save_cache(path: str, meta: dict, gt: dict, preds: list) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"meta": meta, "gt": gt, "predictions": preds}, f)


def load_cache(path: str):
    d = json.load(open(path))
    return d["meta"], d["gt"], d["predictions"]
