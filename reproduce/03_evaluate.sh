#!/usr/bin/env bash
# Evaluates every checkpoint found in <models> (released or retrained) with the
# uniform pycocotools protocol, then writes the summary tables and the figures.
# Predictions are cached in <work>/eval_cache. Inference runs on the CPU, as for
# the paper: GPU inference is faster but shifts low-confidence scores slightly
# (drop --cpu to use it).
source "$(dirname "$0")/common.sh"
"$PY" scripts/eval/run_predict.py --cpu
for g in "paper_polar_*" "r12_*" "r13_*" "r15_*" "r16_*" "r21_*" "r26_*" "rgbs_*"; do
  "$PY" scripts/eval/summarize.py --only "$g"
done
"$PY" scripts/make_figures.py --out "$WORK/figures"
"$PY" scripts/weld_pixel_size.py
