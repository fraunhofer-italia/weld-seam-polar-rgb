# Sourced by the reproduce scripts: folders (see scripts/paths.py) and helpers.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${PYTHON:-python}"                    # first environment (requirements.txt)
TPY="${WELDSEG_PREDICT_PY:-$PY}"          # transformers environment (requirements-transformers.txt)
DATA="$("$PY" -c 'import sys; sys.path.insert(0, "scripts"); import paths; print(paths.DATA)')"
WORK="$("$PY" -c 'import sys; sys.path.insert(0, "scripts"); import paths; print(paths.WORK)')"
MODELS="$("$PY" -c 'import sys; sys.path.insert(0, "scripts"); import paths; print(paths.MODELS)')"
DS="$WORK/datasets"

# yolo <data.yaml> <imgsz> <model> <out folder> <seed> [extra args]
yolo() {
  local data=$1 imgsz=$2 model=$3 out=$4 seed=$5; shift 5
  [ -f "$out/weights/best.pt" ] || [ -f "$out/best.pt" ] && { echo "skip $out"; return; }
  "$PY" scripts/train_yolo.py --data "$data" --imgsz "$imgsz" --models "$model.pt" \
    --project "$(dirname "$out")" --name "$(basename "$out")" --seed "$seed" "$@"
}

# rfdetr <coco dataset> <out folder> [extra args]
rfdetr() {
  local data=$1 out=$2; shift 2
  [ -f "$out/checkpoint_best_total.pth" ] && { echo "skip $out"; return; }
  "$TPY" scripts/train_rfdetr_seg.py --dataset "$data" --output "$out" "$@"
}

# mask2former <coco dataset> <out folder> [extra args]
mask2former() {
  local data=$1 out=$2; shift 2
  [ -d "$out/best" ] || [ -f "$out/model.safetensors" ] && { echo "skip $out"; return; }
  "$TPY" scripts/train_mask2former.py --dataset "$data" --output "$out" "$@"
}
