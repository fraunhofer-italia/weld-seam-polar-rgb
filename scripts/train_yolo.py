"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Trains YOLO segmentation models with the uniform recipe of the paper: default
hyperparameters, online augmentation off (the datasets are augmented offline),
early stopping with patience 50. The run of each model is written to
<project>/<name>/weights/best.pt.

Example (one model, output in the layout of the released checkpoints):
  python scripts/train_yolo.py --data work/datasets/rgb_split/lab/fold0/paper/data.yaml \
      --imgsz 1920 --models yolo11n-seg.pt \
      --project work/models/yolo/rgb_controlled/yolo11n-seg --name fold0
"""
import argparse
import os
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--models", nargs="+", required=True,
                        help="Ultralytics weights to fine-tune, e.g. yolo11n-seg.pt")
    parser.add_argument("--project", required=True, help="output folder")
    parser.add_argument("--name", help="run name (default <case>_<model>)")
    parser.add_argument("--case", default="run", help="prefix of the default run name")
    parser.add_argument("--imgsz", type=int, default=2464)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--multi-scale", action="store_true",
                        help="online scale augmentation: random input size 0.5-1.5x imgsz per "
                             "batch (multi_scale) and random zoom +-50%% (scale=0.5); off by default")
    args = parser.parse_args()
    if args.name and len(args.models) > 1:
        parser.error("--name needs a single model")

    from ultralytics import YOLO

    common = dict(
        data=os.path.expanduser(args.data), project=os.path.abspath(args.project),
        imgsz=args.imgsz, batch=args.batch, epochs=1000, patience=args.patience,
        device=0, workers=4, seed=args.seed, deterministic=True,
        optimizer="auto", lr0=0.01, lrf=0.01, warmup_bias_lr=0.0,
        overlap_mask=True, mask_ratio=4,
        augment=False, auto_augment=None,
        hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=0, scale=0, shear=0,
        perspective=0, flipud=0, fliplr=0, bgr=0, mosaic=0, mixup=0, cutmix=0.0,
        copy_paste=0, erasing=0, close_mosaic=10,
        save=True, plots=False, val=True,
    )
    if args.multi_scale:
        # scale coverage comparable to RF-DETR's default multi-scale training
        common.update(multi_scale=True, scale=0.5)

    for weights in args.models:
        name = args.name or f"{args.case}_{os.path.splitext(os.path.basename(weights))[0]}"
        print(f"=== START {name} ===", flush=True)
        try:
            YOLO(weights).train(name=name, exist_ok=True, **common)
            print(f"=== DONE {name} ===", flush=True)
        except Exception:
            print(f"=== FAILED {name} ===", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
