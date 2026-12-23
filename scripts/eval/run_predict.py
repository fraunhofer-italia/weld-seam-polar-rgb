"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

Write the prediction caches of every manifest run whose checkpoint exists and
whose cache is missing or older than the checkpoint. Resumable; one subprocess
per (run, split), so a crash of one model does not stop the others.

  python scripts/eval/run_predict.py [--only paper_polar] [--cpu] [--list]
"""
import argparse
import fnmatch
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from manifest import cache_path, runs  # noqa: E402

# interpreter with ultralytics, rfdetr and transformers (default: this one)
PREDICT_PY = os.environ.get("WELDSEG_PREDICT_PY", sys.executable)


def ckpt_mtime(path):
    """Modification time of a checkpoint file, or of the newest file in a checkpoint directory."""
    if os.path.isdir(path):
        return max((os.path.getmtime(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs),
                   default=os.path.getmtime(path))
    return os.path.getmtime(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="*", help="glob on run names")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--list", action="store_true", help="only show what would run")
    ap.add_argument("--max", type=int, default=0, help="stop after this many predictions (0 = all)")
    args = ap.parse_args()
    todo = []
    for r in runs():
        if not fnmatch.fnmatch(r["name"], args.only):
            continue
        if not os.path.exists(r["ckpt"]):
            continue
        t_ckpt = ckpt_mtime(r["ckpt"])
        for split, d in r["splits"].items():
            c = cache_path(r, split)
            if not os.path.exists(c) or os.path.getmtime(c) < t_ckpt:
                todo.append((r, split, d))
    print(f"{len(todo)} predictions to write")
    for k, (r, split, d) in enumerate(todo):
        if args.list:
            print("  ", r["name"], split)
            continue
        if args.max and k >= args.max:
            break
        cmd = [PREDICT_PY, os.path.join(HERE, "predict.py"), "--model", r["model"], "--checkpoint", r["ckpt"],
               "--split", d, "--out", cache_path(r, split)]
        if r.get("imgsz"):
            cmd += ["--imgsz", str(r["imgsz"])]
        if args.cpu:
            cmd += ["--cpu"]
        print(f"[{k + 1}/{len(todo)}] {r['name']} {split}", flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True)
        print("   ", (p.stdout.strip().splitlines() or ["(no output)"])[-1] if p.returncode == 0
              else f"FAILED: {p.stderr.strip().splitlines()[-1] if p.stderr.strip() else p.returncode}", flush=True)


if __name__ == "__main__":
    main()
