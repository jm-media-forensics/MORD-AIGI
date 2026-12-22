# -*- coding: utf-8 -*-
"""
Probability-averaging fusion of three single-branch detectors (e.g. BCPR + PiD + NPR),
compared with each pair and each single branch, on clean images and averaged over the
11 perturbations. Decision: mean of the sigmoid probabilities >= 0.5.

  python fuse_three.py --dir logits/encctrl_v1_aggr --run s1:bcpr_encv1agg:pid_encv1agg:npr_encv1agg ...
"""
import argparse
import itertools
import os

import numpy as np

PERT = ["jpeg_95", "jpeg_85", "jpeg_75", "blur_0.5", "blur_1.0", "blur_2.0",
        "noise_0.01", "noise_0.02", "noise_0.05", "resize_0.5", "resize_0.7"]
FAM = {"JPEG": PERT[0:3], "blur": PERT[3:6], "noise": PERT[6:9], "resize": PERT[9:11]}


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x.astype(np.float64), -50, 50)))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--dir", required=True)
    pa.add_argument("--run", action="append", required=True, help="name:bcpr_tag:pid_tag:npr_tag")
    a = pa.parse_args()
    names = ["BCPR", "PiD", "NPR"]
    combos = [(n,) for n in names] + list(itertools.combinations(names, 2)) + [tuple(names)]
    table = {c: [] for c in combos}
    fam = {c: {f: [] for f in FAM} for c in combos}
    for spec in a.run:
        run, *tags = spec.split(":")
        z = {n: np.load(os.path.join(a.dir, f"{t}.npz")) for n, t in zip(names, tags)}
        y = z["BCPR"]["labels"]

        def acc(c, cond):
            p = np.mean([sig(z[n][f"logits_{cond}"][:, 0]) for n in c], axis=0)
            return np.mean((p >= 0.5) == y) * 100

        for c in combos:
            table[c].append((acc(c, "clean"), np.mean([acc(c, k) for k in PERT])))
            for f, ks in FAM.items():
                fam[c][f].append(np.mean([acc(c, k) for k in ks]))
    print(f"{'combination':22s} {'clean':>14s} {'mean11':>14s}   " + "  ".join(f"{f:>12s}" for f in FAM))
    for c in combos:
        v = np.array(table[c])
        ms = lambda col: f"{v[:, col].mean():6.2f}±{v[:, col].std(ddof=1) if len(v) > 1 else 0:4.2f}"
        fs = "  ".join(f"{np.mean(fam[c][f]):6.2f}±{np.std(fam[c][f], ddof=1) if len(v) > 1 else 0:4.2f}" for f in FAM)
        print(f"{'+'.join(c):22s} {ms(0):>14s} {ms(1):>14s}   {fs}")


if __name__ == "__main__":
    main()
