"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Run one checkpoint on one split and cache its predictions (COCO results with
RLE masks, confidence >= --threshold) together with the split's ground truth.
Every metric is then computed from the cache by metrics.py, so models run
once per split. Needs ultralytics, rfdetr and transformers:
  python scripts/eval/predict.py --model yolo \
    --checkpoint <models>/yolo/polarsens_within_sensor/six_maps_original_aug/seed0/best.pt \
    --split work/datasets/polarsens_variants/A_full/test --imgsz 2464 \
    --out work/eval_cache/r12_A_full_s0__test.json

--split accepts a COCO split dir (_annotations.coco.json) or a YOLO split dir
(images/ + labels/). --cpu hides the GPU (useful while it is busy).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["yolo", "rfdetr", "mask2former"], required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=1920, help="YOLO inference size (training imgsz)")
    ap.add_argument("--threshold", type=float, default=0.01,
                    help="keep predictions above this confidence (0.01 = the paper's protocol)")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from pycocotools.coco import COCO
    from common import load_split, save_cache
    from eval_transformers import predict_mask2former, predict_rfdetr, predict_yolo

    gt, img_dir = load_split(args.split)
    coco = COCO()
    coco.dataset = gt
    coco.createIndex()
    ckpt = os.path.abspath(os.path.expanduser(args.checkpoint))
    t0 = time.perf_counter()
    if args.model == "yolo":
        preds = predict_yolo(ckpt, coco, img_dir, args.threshold, args.imgsz)
    elif args.model == "rfdetr":
        preds = predict_rfdetr(ckpt, coco, img_dir, args.threshold)
    else:
        preds = predict_mask2former(ckpt, coco, img_dir, args.threshold)
    dt = time.perf_counter() - t0
    meta = dict(model=args.model, checkpoint=ckpt, split=os.path.abspath(os.path.expanduser(args.split)),
                imgsz=args.imgsz, threshold=args.threshold, seconds=round(dt, 1),
                device="cpu" if args.cpu else "cuda")
    save_cache(args.out, meta, gt, preds)
    print(f"{len(preds)} predictions on {len(gt['images'])} images in {dt:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
