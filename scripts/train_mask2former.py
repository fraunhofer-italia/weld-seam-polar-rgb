"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Mask2Former (Swin-Small, COCO-instance pretrained) fine-tuned on a COCO-layout
dataset (Roboflow layout: images next to _annotations.coco.json in
<dataset>/{train,valid}). The checkpoint with the lowest validation loss is
written to <output>/best, the last one to <output>/last.

  python scripts/train_mask2former.py --dataset <coco dataset> --output <run dir> --seed 0

Note: Mask2Former is trained at a reduced resolution (shorter side ~1024)
for VRAM reasons — a known caveat vs the 2464 YOLO baselines.
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (Mask2FormerForUniversalSegmentation,
                          Mask2FormerImageProcessor)

CHECKPOINT = "facebook/mask2former-swin-small-coco-instance"


class CocoInstanceDataset(Dataset):
    """Yields (PIL image, instance mask HxW int32, {instance_id: class_id})."""

    def __init__(self, split_dir: str):
        self.split_dir = split_dir
        with open(os.path.join(split_dir, "_annotations.coco.json")) as f:
            coco = json.load(f)
        self.images = coco["images"]
        self.anns_by_img = {}
        for ann in coco["annotations"]:
            self.anns_by_img.setdefault(ann["image_id"], []).append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info = self.images[idx]
        image = Image.open(os.path.join(self.split_dir, info["file_name"])).convert("RGB")
        h, w = info["height"], info["width"]
        inst_map = np.zeros((h, w), dtype=np.int32)
        inst2cls = {0: 0}  # background
        import cv2
        for i, ann in enumerate(self.anns_by_img.get(info["id"], []), start=1):
            for seg in ann["segmentation"]:
                pts = np.array(seg, dtype=np.float64).reshape(-1, 2)
                cv2.fillPoly(inst_map, [pts.astype(np.int32)], i)
            # model classes are 0-indexed (num_labels=1 -> only class 0);
            # COCO category ids start at 1, so shift down
            inst2cls[i] = ann["category_id"] - 1
        return image, inst_map, inst2cls


def collate(batch, processor):
    images, maps, mappings = zip(*batch)
    return processor(
        images=list(images),
        segmentation_maps=list(maps),
        instance_id_to_semantic_id=list(mappings),
        return_tensors="pt",
        do_reduce_labels=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--shorter-side", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    os.makedirs(args.output, exist_ok=True)
    processor = Mask2FormerImageProcessor.from_pretrained(
        CHECKPOINT,
        size={"shortest_edge": args.shorter_side, "longest_edge": int(args.shorter_side * 1.25)},
    )
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        CHECKPOINT,
        num_labels=1,  # Weld
        ignore_mismatched_sizes=True,  # new class head
    ).to(args.device)

    train_ds = CocoInstanceDataset(os.path.join(args.dataset, "train"))
    val_ds = CocoInstanceDataset(os.path.join(args.dataset, "valid"))
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4,
                          collate_fn=lambda b: collate(b, processor))
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2,
                        collate_fn=lambda b: collate(b, processor))

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    best_val = float("inf")
    for epoch in range(args.epochs):
        model.train()
        tr_loss = 0.0
        for batch in train_dl:
            batch = {k: (v.to(args.device) if isinstance(v, torch.Tensor)
                         else [t.to(args.device) for t in v]) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            optim.step()
            optim.zero_grad()
            tr_loss += out.loss.item()
        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for batch in val_dl:
                batch = {k: (v.to(args.device) if isinstance(v, torch.Tensor)
                             else [t.to(args.device) for t in v]) for k, v in batch.items()}
                va_loss += model(**batch).loss.item()
        tr_loss /= max(len(train_dl), 1)
        va_loss /= max(len(val_dl), 1)
        print(f"epoch {epoch + 1}/{args.epochs} train_loss={tr_loss:.4f} val_loss={va_loss:.4f}", flush=True)
        model.save_pretrained(os.path.join(args.output, "last"))
        processor.save_pretrained(os.path.join(args.output, "last"))
        if va_loss < best_val:
            best_val = va_loss
            model.save_pretrained(os.path.join(args.output, "best"))
            processor.save_pretrained(os.path.join(args.output, "best"))
            print(f"  new best (val_loss={va_loss:.4f})", flush=True)


if __name__ == "__main__":
    main()
