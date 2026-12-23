"""
Copyright (c) 2025-2026 Fraunhofer Italia Research Scarl. SPDX-License-Identifier: MIT

All metrics of the paper from the prediction caches (CPU only):
  python scripts/eval/summarize.py [--only 'paper_polar_*'] [--boot 2000]

Per run (test split; threshold selected on valid, see metrics.py):
  map_mAP50/_95       per image, all maps pooled (the paper's protocol)
  weld_mAP50/_95      multimap only: one fused prediction per weld
  int_mAP50/_95       multimap only: the intensity images (v2) only
  lomo_v<k>_mAP50     multimap only: fusion without map k
  thr, P, R, F1, FPimg, bIoU, cl_mean, cl_p95, coverage   at the operating point
  cr_*                closerange split, if present (zero-shot)
  sw_<factor>_mAP50/_95  synthetic zoom / rotation sweep (sweep.py), if present
Per group: mean and population std over runs; bootstrap 95 % interval of the
headline score (weld_mAP50 for multimap, map_mAP50 otherwise).
Cross-validation groups (runs with a "fold"): the test folds of each replicate
(run key "rep", default the seed) are pooled, so that every unit is scored
once; pooled_<headline> is computed on the pooled set (mean/std over
replicates) and the bootstrap resamples the pooled units. The sweep splits
are pooled in the same way (pooled_sw_<factor>_mAP50).
Writes <cache>/summary_runs.csv and <cache>/summary_groups.csv.
"""
import argparse
import csv
import fnmatch
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
from common import load_cache, parse_name  # noqa: E402
from manifest import CACHE, cache_path, runs  # noqa: E402



def sd(vals):
    """Sample standard deviation (n - 1); 0 for a single value."""
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

def evaluate(run):
    out = {"name": run["name"], "group": run["group"], "seed": run["seed"]}
    _, gv, pv = load_cache(cache_path(run, "valid"))
    _, gt, pt = load_cache(cache_path(run, "test"))
    thr = M.select_threshold(gv, pv)
    for k, v in M.coco_map(gt, pt).items():
        out[f"map_{k}"] = v
    boot_unit = (gt, pt)
    if run["kind"] == "multimap":
        gf, pf = M.fuse_welds(gt, pt)
        boot_unit = (gf, pf)
        for k, v in M.coco_map(gf, pf).items():
            out[f"weld_{k}"] = v
        gi, pi = M.subset(gt, pt, lambda f: parse_name(f)[1] == 2)
        for k, v in M.coco_map(gi, pi).items():
            out[f"int_{k}"] = v
        present = sorted({parse_name(im["file_name"])[1] for im in gt["images"]})
        for m in present:
            g5, p5 = M.fuse_welds(gt, pt, maps=[x for x in present if x != m])
            out[f"lomo_v{m}_mAP50"] = M.coco_map(g5, p5)["mAP50"]
    out.update({k: float(v) for k, v in M.prf(gt, pt, thr).items()})
    mm = M.mask_metrics(gt, pt, thr)
    out.update(bIoU=mm["boundary_IoU"], cl_mean=mm["centerline_mean_px"],
               cl_p95=mm["centerline_p95_px"], coverage=mm["coverage"])
    if "closerange" in run["splits"] and os.path.exists(cache_path(run, "closerange")):
        _, gc, pc = load_cache(cache_path(run, "closerange"))
        for k, v in M.coco_map(gc, pc).items():
            out[f"cr_{k}"] = v
        out.update({f"cr_{k}": v for k, v in M.prf(gc, pc, thr).items() if k != "thr"})
        mc = M.mask_metrics(gc, pc, thr)
        out.update(cr_bIoU=mc["boundary_IoU"], cr_coverage=mc["coverage"])
    sweep = {}
    for split in sorted(run["splits"]):
        if split.startswith("sweep_") and os.path.exists(cache_path(run, split)):
            _, gs, ps = load_cache(cache_path(run, split))
            fac = split[len("sweep_"):]
            sweep[fac] = (gs, ps)
            for k, v in M.coco_map(gs, ps).items():
                out[f"sw_{fac}_{k}"] = v
    return out, boot_unit, sweep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="*")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    rows, units, sweeps, kinds = [], {}, {}, {}
    for r in runs():
        if not fnmatch.fnmatch(r["name"], args.only):
            continue
        if not all(os.path.exists(cache_path(r, s)) for s in ("valid", "test")):
            continue
        row, unit, sweep = evaluate(r)
        rows.append(row)
        units.setdefault(r["group"], []).append((r.get("rep", r["seed"]), r.get("fold"), unit))
        sweeps.setdefault(r["group"], []).append((r.get("rep", r["seed"]), r.get("fold"), sweep))
        kinds[r["group"]] = r["kind"]
        print(r["name"], {k: round(v, 3) for k, v in row.items() if isinstance(v, float) and "lomo" not in k},
              flush=True)
    if not rows:
        print("nothing to summarize")
        return
    os.makedirs(CACHE, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("name", "group", "seed"), k))
    suffix = "" if args.only == "*" else "_" + args.only.replace("*", "").strip("_")
    with open(f"{CACHE}/summary_runs{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    groups = []
    for g in dict.fromkeys(r["group"] for r in rows):
        rs = [r for r in rows if r["group"] == g]
        agg = {"group": g, "n_runs": len(rs)}
        for k in keys:
            vals = [r[k] for r in rs if isinstance(r.get(k), float) and not np.isnan(r[k])]
            if vals and k not in ("seed",):
                agg[f"{k}_mean"], agg[f"{k}_std"] = float(np.mean(vals)), float(sd(vals))
        head = "weld_mAP50" if kinds[g] == "multimap" else "map_mAP50"
        boot_units = [u for _, _, u in units[g]]
        if any(f is not None for _, f, _ in units[g]):
            reps = {}
            for rep, f, u in units[g]:
                reps.setdefault(rep, {})[f] = u
            n_folds = max(len(v) for v in reps.values())
            boot_units = [M.merge([v[f] for f in sorted(v)]) for v in reps.values() if len(v) == n_folds]
            pooled = [M.coco_map(gg, pp)["mAP50"] for gg, pp in boot_units]
            agg["n_complete_reps"] = len(boot_units)
            if pooled:
                agg[f"pooled_{head}_mean"], agg[f"pooled_{head}_std"] = float(np.mean(pooled)), float(sd(pooled))
                print(f"GROUP {g}: pooled over {n_folds} folds, {len(pooled)} complete replicate(s): "
                      f"{head} {np.mean(pooled):.3f} ± {sd(pooled):.3f}", flush=True)
            sw = {}
            for rep, f, d in sweeps[g]:
                for fac, u in d.items():
                    sw.setdefault(fac, {}).setdefault(rep, {})[f] = u
            for fac, by_rep in sw.items():
                vals = [M.coco_map(*M.merge([v[f] for f in sorted(v)]))["mAP50"]
                        for v in by_rep.values() if len(v) == n_folds]
                if vals:
                    agg[f"pooled_sw_{fac}_mAP50_mean"] = float(np.mean(vals))
                    agg[f"pooled_sw_{fac}_mAP50_std"] = float(sd(vals))
        if args.boot and boot_units:
            _, lo, hi = M.bootstrap(boot_units, lambda gg, pp: M.coco_map(gg, pp)["mAP50"], B=args.boot)
            agg[f"{head}_ci_lo"], agg[f"{head}_ci_hi"] = lo, hi
        groups.append(agg)
        print(f"GROUP {g}: {head} {agg.get(head + '_mean', float('nan')):.3f} "
              f"± {agg.get(head + '_std', float('nan')):.3f}"
              + (f"  CI [{agg[head + '_ci_lo']:.3f}, {agg[head + '_ci_hi']:.3f}]"
                 if head + "_ci_lo" in agg else ""), flush=True)
    gkeys = sorted({k for a in groups for k in a}, key=lambda k: (k not in ("group", "n_runs"), k))
    with open(f"{CACHE}/summary_groups{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=gkeys)
        w.writeheader()
        w.writerows(groups)
    print(f"-> {CACHE}/summary_runs{suffix}.csv, summary_groups{suffix}.csv")


if __name__ == "__main__":
    main()
