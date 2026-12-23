"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Inference functions of the three model families (used by eval/predict.py),
and a stand-alone evaluation of one checkpoint on one COCO-layout split with
pycocotools, which also measures the latency of Table 3 (total time including
model loading, divided by the number of images), e.g.:
  python scripts/eval_transformers.py \
      --model rfdetr --checkpoint <run>/checkpoint_best_total.pth \
      --split work/datasets/polarsens_roboflow_augmented_coco/valid
"""
import argparse
import csv
import json
import os
import sys
from datetime import date

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

LEDGER_FIELDS = ["date", "case", "model", "run_dir", "split", "images",
                 "box_mAP50", "box_mAP50_95", "mask_mAP50", "mask_mAP50_95",
                 "box_P", "box_R", "mask_P", "mask_R",
                 "infer_ms_img", "fps", "params_M", "model_MB",
                 "epochs_trained", "train_hours", "gpu", "imgsz", "notes"]


def rle_encode(binary_mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def rfdetr_train_resolution(checkpoint: str):
    """Training resolution of an RF-DETR run (training_config.json next to the
    checkpoint), or None if it was not recorded."""
    cfg = os.path.join(os.path.dirname(checkpoint), "training_config.json")
    try:
        with open(cfg) as f:
            return int(json.load(f)["model_config"]["resolution"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def predict_rfdetr(checkpoint: str, coco: COCO, split_dir: str, threshold: float):
    """RF-DETR predictions at the training resolution. Loading a checkpoint
    without it falls back to the class default (384 px for RF-DETR-Seg-S), so
    models trained at 1120 px were scored on images about three times smaller.
    The inference side must be a multiple of patch_size * num_windows (24 for
    Seg-S): the training resolution is rounded up to the next multiple."""
    from rfdetr import RFDETRSegSmall
    res = rfdetr_train_resolution(checkpoint)
    if res is None:
        raise ValueError(f"no training resolution recorded for {checkpoint}")
    model = RFDETRSegSmall(pretrain_weights=checkpoint, resolution=res)
    mc = model.model_config
    block = mc.patch_size * mc.num_windows
    side = -(-res // block) * block
    results = []
    for img_id, info in coco.imgs.items():
        image = Image.open(os.path.join(split_dir, info["file_name"])).convert("RGB")
        det = model.predict(image, threshold=threshold, shape=(side, side))
        masks = det.mask if det.mask is not None else []
        for i in range(len(det)):
            results.append({
                "image_id": img_id,
                "category_id": 1,
                "score": float(det.confidence[i]),
                "bbox": [float(det.xyxy[i][0]), float(det.xyxy[i][1]),
                         float(det.xyxy[i][2] - det.xyxy[i][0]),
                         float(det.xyxy[i][3] - det.xyxy[i][1])],
                "segmentation": rle_encode(masks[i]) if len(masks) else None,
            })
    return results


def predict_yolo(checkpoint: str, coco: COCO, split_dir: str, threshold: float, imgsz: int = 1920):
    """Ultralytics checkpoint through the same COCO-results path as the
    transformers, so all model families share one evaluation protocol."""
    from ultralytics import YOLO
    model = YOLO(checkpoint)
    results = []
    for img_id, info in coco.imgs.items():
        r = model.predict(os.path.join(split_dir, info["file_name"]),
                          conf=threshold, imgsz=imgsz, verbose=False)[0]
        if r.masks is None:
            continue
        h, w = info["height"], info["width"]
        for i in range(len(r.boxes)):
            polys = [p.flatten().tolist() for p in [r.masks.xy[i]] if len(p) >= 3]
            if not polys:
                continue
            rles = mask_utils.frPyObjects(polys, h, w)
            rle = mask_utils.merge(rles)
            rle["counts"] = rle["counts"].decode("utf-8")
            x0, y0, x1, y1 = r.boxes.xyxy[i].tolist()
            results.append({
                "image_id": img_id,
                "category_id": 1,
                "score": float(r.boxes.conf[i]),
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "segmentation": rle,
            })
    return results


def predict_mask2former(checkpoint: str, coco: COCO, split_dir: str, threshold: float):
    from transformers import (Mask2FormerForUniversalSegmentation,
                              Mask2FormerImageProcessor)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = Mask2FormerImageProcessor.from_pretrained(checkpoint)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(checkpoint).to(device).eval()
    results = []
    for img_id, info in coco.imgs.items():
        image = Image.open(os.path.join(split_dir, info["file_name"])).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        processed = processor.post_process_instance_segmentation(
            outputs, target_sizes=[(info["height"], info["width"])],
            threshold=threshold, return_binary_maps=True)[0]
        seg_maps, segments = processed["segmentation"], processed["segments_info"]
        for i, seg in enumerate(segments):
            binary = seg_maps[i].cpu().numpy() > 0.5
            if not binary.any():
                continue
            ys, xs = np.where(binary)
            results.append({
                "image_id": img_id,
                "category_id": 1,
                "score": float(seg["score"]),
                "bbox": [float(xs.min()), float(ys.min()),
                         float(xs.max() - xs.min()), float(ys.max() - ys.min())],
                "segmentation": rle_encode(binary),
            })
    return results


def coco_eval(coco: COCO, results: list, iou_type: str) -> dict:
    if not results:
        return {"mAP50": 0.0, "mAP50_95": 0.0}
    dt = coco.loadRes([r for r in results if r.get("segmentation") or iou_type == "bbox"])
    ev = COCOeval(coco, dt, iou_type)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"mAP50_95": float(ev.stats[0]), "mAP50": float(ev.stats[1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["rfdetr", "mask2former", "yolo"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True, help="COCO split dir with _annotations.coco.json")
    parser.add_argument("--case", default="polarsens_multimap_fixed")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=1920, help="yolo predict resolution")
    parser.add_argument("--ledger", default=os.path.join(paths.WORK, "results_ledger.csv"))
    args = parser.parse_args()

    split_dir = os.path.abspath(os.path.expanduser(args.split))
    coco = COCO(os.path.join(split_dir, "_annotations.coco.json"))

    import time
    t0 = time.perf_counter()
    if args.model == "yolo":
        results = predict_yolo(os.path.expanduser(args.checkpoint), coco, split_dir, args.threshold, args.imgsz)
    elif args.model == "rfdetr":
        results = predict_rfdetr(os.path.expanduser(args.checkpoint), coco, split_dir, args.threshold)
    else:
        results = predict_mask2former(os.path.expanduser(args.checkpoint), coco, split_dir, args.threshold)
    elapsed = time.perf_counter() - t0
    ms_img = 1000.0 * elapsed / max(len(coco.imgs), 1)  # includes model load: amortized upper bound
    print(f"{len(results)} predictions on {len(coco.imgs)} images ({ms_img:.0f} ms/img)")

    ckpt_path = os.path.expanduser(args.checkpoint)
    if os.path.isdir(ckpt_path):
        model_mb = sum(os.path.getsize(os.path.join(dp, f))
                       for dp, _, fs in os.walk(ckpt_path) for f in fs) / 1e6
    else:
        model_mb = os.path.getsize(ckpt_path) / 1e6
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    box = coco_eval(coco, results, "bbox")
    seg = coco_eval(coco, results, "segm")

    new_file = not os.path.exists(args.ledger)
    with open(args.ledger, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "date": date.today().isoformat(),
            "case": args.case,
            "model": f"{args.model}:{os.path.basename(os.path.dirname(os.path.dirname(ckpt_path))) if os.path.basename(os.path.dirname(ckpt_path)) == 'weights' else os.path.basename(os.path.dirname(ckpt_path)) or ckpt_path}",
            "run_dir": os.path.dirname(os.path.expanduser(args.checkpoint)),
            "split": os.path.basename(split_dir),
            "images": len(coco.imgs),
            "box_mAP50": round(box["mAP50"], 4),
            "box_mAP50_95": round(box["mAP50_95"], 4),
            "mask_mAP50": round(seg["mAP50"], 4),
            "mask_mAP50_95": round(seg["mAP50_95"], 4),
            "box_P": "", "box_R": "", "mask_P": "", "mask_R": "",
            "infer_ms_img": round(ms_img, 2),
            "fps": round(1000.0 / max(ms_img, 1e-6), 1),
            "params_M": "",
            "model_MB": round(model_mb, 1),
            "epochs_trained": "", "train_hours": "",
            "gpu": gpu_name, "imgsz": "",
            "notes": f"COCOeval, threshold={args.threshold}; ms/img includes model loading",
        })
    print(f"ledger updated: box mAP50-95={box['mAP50_95']:.3f}, mask mAP50-95={seg['mAP50_95']:.3f}")


if __name__ == "__main__":
    main()
