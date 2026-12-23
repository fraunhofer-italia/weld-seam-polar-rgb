#!/usr/bin/env bash
# Trains every model of the paper into <models>, in the layout of the released
# checkpoints (one Ultralytics, RF-DETR or Mask2Former run per folder). Runs that
# already have a checkpoint are skipped, so the script can be resumed, and an
# argument restricts it to one block: polarsens | ablation | cv | rgb.
# About 30 GPU-days on one RTX 3090 for everything.
source "$(dirname "$0")/common.sh"
ONLY="${1:-all}"
CNNS="yolo11n-seg yolo11s-seg yolo11m-seg yolov8s-seg"
Y="$MODELS/yolo"; R="$MODELS/rfdetr"; M="$MODELS/mask2former"

if [ "$ONLY" = all ] || [ "$ONLY" = polarsens ]; then
  # six-map models on the fixed split, three seeds. The seed-0 CNNs used patience 100,
  # and the seed-0 transformers the library default seed (no --seed).
  PS="$DATA/polarsens_roboflow_augmented/data.yaml"; PC="$DS/polarsens_roboflow_augmented_coco"
  for s in 0 1 2; do
    pat=50; [ "$s" = 0 ] && pat=100
    for m in $CNNS; do yolo "$PS" 2464 "$m" "$Y/polarsens_fixed_split/$m/seed$s" "$s" --patience "$pat"; done
    seed=(--seed "$s"); [ "$s" = 0 ] && seed=()
    rfdetr "$PC" "$R/polarsens_fixed_split/rfdetr/seed$s" "${seed[@]}"
    mask2former "$PC" "$M/polarsens_fixed_split/mask2former/seed$s" "${seed[@]}"
  done
fi

if [ "$ONLY" = all ] || [ "$ONLY" = ablation ]; then
  # within-sensor ablation and replication control, YOLOv11-n, three seeds
  declare -A ARM=(
    [I1_intensity]=intensity_x1 [I6_intensity_rep]=intensity_replicated_x6
    [S_dolp]=dolp [S_aolp_inv]=aolp_angle_preserving_aug
    [S_aolp_corr]=aolp_full_aug_angle_corrected [T_stokes]=stokes
    [A_full]=six_maps_original_aug [B_aolp_invariant]=six_maps_angle_preserving_aolp_aug
    [D_aolp_corrected]=six_maps_aolp_angle_corrected [C_no_aolp]=five_maps_no_aolp)
  for v in "${!ARM[@]}"; do
    for s in 0 1 2; do
      yolo "$DS/polarsens_variants/$v/data.yaml" 2464 yolo11n-seg \
        "$Y/polarsens_within_sensor/${ARM[$v]}/seed$s" "$s"
    done
  done
fi

if [ "$ONLY" = all ] || [ "$ONLY" = cv ]; then
  # PolarSens 5-fold cross-validation, YOLOv11-n and RF-DETR, seed 0
  for f in 0 1 2 3 4; do
    yolo "$DS/polarsens_cv/fold$f/data.yaml" 2464 yolo11n-seg "$Y/polarsens_cv/yolo11n-seg/fold$f" 0
    rfdetr "$DS/polarsens_cv/fold$f/coco" "$R/polarsens_cv/rfdetr/fold$f" --seed 0
  done
fi

if [ "$ONLY" = all ] || [ "$ONLY" = rgb ]; then
  # RGB 3-fold cross-validation, seed 0
  for ds in lab industrial; do
    pub=rgb_controlled; [ "$ds" = industrial ] && pub=rgb_industrial
    for f in 0 1 2; do
      F="$DS/rgb_split/$ds/fold$f"
      for m in $CNNS; do yolo "$F/paper/data.yaml" 1920 "$m" "$Y/$pub/$m/fold$f" 0; done
      rfdetr "$F/paper_coco" "$R/$pub/rfdetr/fold$f" --seed 0
      mask2former "$F/paper_coco" "$M/$pub/mask2former/fold$f" --seed 0
      # same augmentation and training-set size as the six-map PolarSens set
      yolo "$F/matched/data.yaml" 1920 yolo11n-seg "$Y/${pub}_matched_augmentation/yolo11n-seg/fold$f" 0
      if [ "$ds" = lab ]; then
        for m in yolo11n-seg yolo11s-seg; do
          yolo "$F/paper/data.yaml" 1920 "$m" "$Y/${pub}_multiscale_training/$m/fold$f" 0 --multi-scale
        done
        rfdetr "$F/paper_coco" "$R/${pub}_rfdetr_without_multiscale/rfdetr/fold$f" --seed 0 --no-multi-scale
        yolo "$F/paper/data.yaml" 1120 yolo11n-seg "$Y/${pub}_input_1120px/yolo11n-seg/fold$f" 0
      fi
    done
  done
fi
