"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Every evaluation of the paper, as a list of runs. A run is evaluated only if
its checkpoint exists. Checkpoints are looked up in the layout of the released
model repositories (<MODELS>/yolo, <MODELS>/rfdetr, <MODELS>/mask2former, see
scripts/paths.py); the training scripts of reproduce/ write the same layout.

Fields
  name     unique id, also the cache file prefix
  group    runs of the same configuration (seeds/folds are aggregated)
  model    yolo | rfdetr | mask2former
  ckpt     checkpoint path
  splits   {"valid": dir, "test": dir, ...} (COCO or YOLO split dirs)
  imgsz    YOLO inference size (= training imgsz)
  kind     multimap (several maps per weld: fusion, leave-one-map-out,
           intensity-only subset) | single (one image per unit)
  seed     training seed (or fold id for cross-validation)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

DS = paths.DS
CACHE = paths.CACHE
CNNS = ["yolo11n-seg", "yolo11s-seg", "yolo11m-seg", "yolov8s-seg"]

# variant of polarsens_variants -> folder of the released checkpoints
WITHIN = {
    "I1_intensity": "intensity_x1",
    "I6_intensity_rep": "intensity_replicated_x6",
    "S_dolp": "dolp",
    "S_aolp_inv": "aolp_angle_preserving_aug",
    "S_aolp_corr": "aolp_full_aug_angle_corrected",
    "T_stokes": "stokes",
    "A_full": "six_maps_original_aug",
    "B_aolp_invariant": "six_maps_angle_preserving_aolp_aug",
    "D_aolp_corrected": "six_maps_aolp_angle_corrected",
    "C_no_aolp": "five_maps_no_aolp",
}


def _yolo(rel):
    d = os.path.join(paths.MODELS, "yolo", rel)
    for p in (os.path.join(d, "best.pt"), os.path.join(d, "weights", "best.pt")):
        if os.path.exists(p):
            return p
    return os.path.join(d, "best.pt")


def _rfdetr(rel):
    return os.path.join(paths.MODELS, "rfdetr", rel, "checkpoint_best_total.pth")


def _m2f(rel):
    d = os.path.join(paths.MODELS, "mask2former", rel)
    return os.path.join(d, "best") if os.path.isdir(os.path.join(d, "best")) else d


def _splits(root):
    return {"valid": f"{root}/valid", "test": f"{root}/test"}


def runs():
    R = []
    # --- PolarSens multi-map, fixed split, three seeds (Roboflow-augmented training set)
    paper = f"{DS}/polarsens_roboflow_augmented_coco"
    for s in (0, 1, 2):
        for m in CNNS:
            R.append(dict(name=f"paper_polar_{m}_s{s}", group=f"paper_polar_{m}", model="yolo",
                          ckpt=_yolo(f"polarsens_fixed_split/{m}/seed{s}"), splits=_splits(paper),
                          imgsz=2464, kind="multimap", seed=s))
        R.append(dict(name=f"paper_polar_rfdetr_s{s}", group="paper_polar_rfdetr", model="rfdetr",
                      ckpt=_rfdetr(f"polarsens_fixed_split/rfdetr/seed{s}"), splits=_splits(paper),
                      imgsz=None, kind="multimap", seed=s))
        R.append(dict(name=f"paper_polar_m2f_s{s}", group="paper_polar_m2f", model="mask2former",
                      ckpt=_m2f(f"polarsens_fixed_split/mask2former/seed{s}"), splits=_splits(paper),
                      imgsz=None, kind="multimap", seed=s))
    # --- within-sensor ablation and replication control, YOLOv11-n, three seeds
    arms = (("r12", "A_full", "multimap"), ("r12", "B_aolp_invariant", "multimap"),
            ("r12", "C_no_aolp", "multimap"), ("r13", "I1_intensity", "single"),
            ("r13", "I6_intensity_rep", "single"), ("r15", "S_dolp", "single"),
            ("r15", "S_aolp_inv", "single"), ("r16", "D_aolp_corrected", "multimap"),
            ("r16", "S_aolp_corr", "single"), ("r16", "T_stokes", "single"))
    for prefix, v, kind in arms:
        for s in (0, 1, 2):
            R.append(dict(name=f"{prefix}_{v}_s{s}", group=f"{prefix}_{v}", model="yolo",
                          ckpt=_yolo(f"polarsens_within_sensor/{WITHIN[v]}/seed{s}"),
                          splits=_splits(f"{DS}/polarsens_variants/{v}"), imgsz=2464, kind=kind, seed=s))
    # --- 5-fold weld-level cross-validation, YOLOv11-n and RF-DETR, one seed per fold
    for f in range(5):
        cv = _splits(f"{DS}/polarsens_cv/fold{f}")
        R.append(dict(name=f"r21_cv_f{f}_s0", group="r21_cv_s0", model="yolo",
                      ckpt=_yolo(f"polarsens_cv/yolo11n-seg/fold{f}"), splits=cv, imgsz=2464,
                      kind="multimap", seed=0, fold=f))
        R.append(dict(name=f"r26_rfdetr_cv_f{f}_s0", group="r26_rfdetr_cv_s0", model="rfdetr",
                      ckpt=_rfdetr(f"polarsens_cv/rfdetr/fold{f}"), splits=cv, imgsz=None,
                      kind="multimap", seed=0, fold=f))
    # --- RGB, 3-fold cross-validation over groups of photos (build_rgb_splits.py),
    # one seed per fold; every RGB model is also evaluated zero-shot on the close-range set
    cr = os.path.join(paths.DATA, "close_range")
    for ds, pub in (("lab", "rgb_controlled"), ("industrial", "rgb_industrial")):
        root = f"{DS}/rgb_split/{ds}"
        for f in range(3):
            s = 0
            sp = _splits(f"{root}/fold{f}/paper_coco")
            sp["closerange"] = cr
            if ds == "lab":
                # synthetic zoom / in-plane rotation of this fold's test split (sweep.py)
                sw = f"{root}/fold{f}/sweep"
                for fac in sorted(os.listdir(sw)) if os.path.isdir(sw) else ():
                    sp[f"sweep_{fac}"] = f"{sw}/{fac}"
            base = dict(seed=s, rep=s, fold=f, kind="single")
            for m in CNNS:
                R.append(dict(base, name=f"rgbs_{ds}_{m}_f{f}_s{s}", group=f"rgbs_{ds}_{m}", model="yolo",
                              ckpt=_yolo(f"{pub}/{m}/fold{f}"), splits=sp, imgsz=1920))
            R.append(dict(base, name=f"rgbs_{ds}_rfdetr_f{f}_s{s}", group=f"rgbs_{ds}_rfdetr", model="rfdetr",
                          ckpt=_rfdetr(f"{pub}/rfdetr/fold{f}"), splits=sp, imgsz=None))
            R.append(dict(base, name=f"rgbs_{ds}_m2f_f{f}_s{s}", group=f"rgbs_{ds}_m2f", model="mask2former",
                          ckpt=_m2f(f"{pub}/mask2former/fold{f}"), splits=sp, imgsz=None))
            # matched augmentation and training-set size, YOLOv11-n
            R.append(dict(base, name=f"rgbs_{ds}_matched_f{f}_s{s}", group=f"rgbs_{ds}_matched",
                          model="yolo", ckpt=_yolo(f"{pub}_matched_augmentation/yolo11n-seg/fold{f}"),
                          splits=_splits(f"{root}/fold{f}/matched"), imgsz=1920))
            if ds != "lab":
                continue
            # multi-scale CNNs, RF-DETR without multi-scale, YOLOv11-n at 1120 px
            for m in ("yolo11n-seg", "yolo11s-seg"):
                R.append(dict(base, name=f"rgbs_lab_ms_{m}_f{f}_s{s}", group=f"rgbs_lab_ms_{m}",
                              model="yolo", ckpt=_yolo(f"{pub}_multiscale_training/{m}/fold{f}"),
                              splits=sp, imgsz=1920))
            R.append(dict(base, name=f"rgbs_lab_rfdetr_noms_f{f}_s{s}", group="rgbs_lab_rfdetr_noms",
                          model="rfdetr", ckpt=_rfdetr(f"{pub}_rfdetr_without_multiscale/rfdetr/fold{f}"),
                          splits=sp, imgsz=None))
            R.append(dict(base, name=f"rgbs_lab_r1120_f{f}_s{s}", group="rgbs_lab_r1120", model="yolo",
                          ckpt=_yolo(f"{pub}_input_1120px/yolo11n-seg/fold{f}"), splits=sp, imgsz=1120))
    return R


def cache_path(run, split):
    return f"{CACHE}/{run['name']}__{split}.json"
