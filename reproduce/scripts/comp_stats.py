# -*- coding: utf-8 -*-
"""
R1-9: complementarity of the BCPR and PiD branches per perturbation and per generator,
over several seeds. For each seed (a separately trained BCPR / PiD pair):
  Pearson r between the two branches' logits,
  error-set Jaccard (images misclassified by both / by either, decision logit > 0),
  oracle Acc (an image counts as correct if either branch is correct),
  MORD Acc (probability averaging) and the better single branch's Acc.
Reported as mean +- std over seeds; per-generator statistics on clean images.

  python comp_stats.py --dir logits/encctrl_v1_aggr \
      --run bcpr_encv1agg:pid_encv1agg --run bcpr_encv1agg_s2:pid_encv1agg_s2 --out results/comp_v1_aggr.md
"""
import argparse
import os

import numpy as np

CONDS = ["clean", "jpeg_95", "jpeg_85", "jpeg_75", "blur_0.5", "blur_1.0", "blur_2.0",
         "noise_0.01", "noise_0.02", "noise_0.05", "resize_0.5", "resize_0.7"]


def stats(lb, lp, y):
    cb, cp = (lb > 0) == y, (lp > 0) == y
    wb, wp = ~cb, ~cp
    union = (wb | wp).sum()
    return {"r": float(np.corrcoef(lb, lp)[0, 1]),
            "jaccard": float((wb & wp).sum() / union) if union else 0.0,
            "oracle": float((cb | cp).mean()) * 100,
            "mord": float(((lb + lp > 0) == y).mean()) * 100,
            "best_single": float(max(cb.mean(), cp.mean())) * 100}


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--dir", required=True)
    pa.add_argument("--run", action="append", required=True, help="bcpr_tag:pid_tag")
    pa.add_argument("--out", required=True)
    a = pa.parse_args()
    runs = [r.split(":") for r in a.run]
    Z = [(np.load(os.path.join(a.dir, f"{b}.npz")), np.load(os.path.join(a.dir, f"{p}.npz"))) for b, p in runs]
    y, g = Z[0][0]["labels"], Z[0][0]["gens"]
    names = [str(n) for n in Z[0][0]["gen_names"]]
    keys = ["r", "jaccard", "oracle", "mord", "best_single"]
    fmt = lambda v, k: f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}" if k in ("r", "jaccard") \
        else f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"

    md = [f"# BCPR / PiD complementarity ({a.dir}; {len(runs)} seeds, mean ± std)", "",
          "## Per condition (pooled test set)", "",
          "| condition | Pearson r | error Jaccard | oracle Acc | MORD Acc | better branch Acc |",
          "|---|---:|---:|---:|---:|---:|"]
    allc = {k: [] for k in keys}
    for c in CONDS:
        per = [stats(zb[f"logits_{c}"][:, 0], zp[f"logits_{c}"][:, 0], y) for zb, zp in Z]
        md.append(f"| {c} | " + " | ".join(fmt([s[k] for s in per], k) for k in keys) + " |")
        if c != "clean":
            for k in keys:
                allc[k].append([s[k] for s in per])
    mean11 = {k: np.mean(np.array(allc[k]), axis=0) for k in keys}  # per seed, mean over 11
    md.append("| **mean of 11 perturbations** | " + " | ".join(fmt(mean11[k], k) for k in keys) + " |")

    md += ["", "## Per generator (clean)", "",
           "| generator | Pearson r | error Jaccard | oracle Acc | MORD Acc | better branch Acc |",
           "|---|---:|---:|---:|---:|---:|"]
    for gi, n in enumerate(names):
        m = g == gi
        per = [stats(zb["logits_clean"][m, 0], zp["logits_clean"][m, 0], y[m]) for zb, zp in Z]
        md.append(f"| {n} | " + " | ".join(fmt([s[k] for s in per], k) for k in keys) + " |")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
