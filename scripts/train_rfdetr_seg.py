"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

RF-DETR-Seg (Small) fine-tuned on a COCO-layout dataset (Roboflow layout:
images next to _annotations.coco.json in <dataset>/{train,valid,test}).
The best checkpoint is <output>/checkpoint_best_total.pth.

  python scripts/train_rfdetr_seg.py --dataset <coco dataset> --output <run dir> --seed 0

Note: RF-DETR works at its own (DINOv2-patch-aligned) resolution, not the
2464 used by the YOLO baselines — resolution must be divisible by 56.
This is a known caveat for the comparison and is recorded in the run config.
"""
import argparse
import glob
import os

from rfdetr import RFDETRSegSmall


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    # full-res masks are VRAM-heavy: batch 1 + accum 16 keeps the effective
    # batch at 16 within the 3090's 24 GB (shared with other users' processes)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=1120, help="must be divisible by 56")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-multi-scale", action="store_true",
                        help="disable RF-DETR's default multi-scale training "
                             "(multi_scale and expanded_scales)")
    args = parser.parse_args()
    extra = dict(multi_scale=False, expanded_scales=False) if args.no_multi_scale else {}

    model = RFDETRSegSmall(resolution=args.resolution)
    model.train(
        dataset_dir=args.dataset,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch,
        grad_accum_steps=args.grad_accum,
        early_stopping=True,
        # rfdetr default patience is 10 epochs — far more aggressive than the
        # YOLO baselines (patience 100/1000): align the stopping budget
        early_stopping_patience=30,
        seed=args.seed,
        **extra,
    )
    # periodic checkpoint_<epoch>.ckpt files (~0.6 GB each) only serve to resume
    # an interrupted run; evaluation uses checkpoint_best_total.pth. Drop them once
    # training has finished, keeping last.ckpt.
    for f in glob.glob(os.path.join(args.output, "checkpoint_*.ckpt")):
        if os.path.basename(f)[len("checkpoint_"):-len(".ckpt")].isdigit():
            os.remove(f)


if __name__ == "__main__":
    main()
