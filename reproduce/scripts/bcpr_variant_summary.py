# -*- coding: utf-8 -*-
"""
Summary for run_bcpr_variants.sh: clean / per-family / mean-of-11 accuracy of each BCPR variant
(seed 1) on the format-matched pool, alone and fused with the PiD branch of seed 1, next to the
default BCPR configuration (seeds 1-3: mean, std, and seed-1 value).
"""
import argparse

import numpy as np

D = "logits/encctrl_v1_aggr/"
FAM = {"jpeg": ["jpeg_95", "jpeg_85", "jpeg_75"], "blur": ["blur_0.5", "blur_1.0", "blur_2.0"],
       "noise": ["noise_0.01", "noise_0.02", "noise_0.05"], "resize": ["resize_0.5", "resize_0.7"]}
C11 = sum(FAM.values(), [])
sig = lambda x: 1 / (1 + np.exp(-x))


def load(tag):
    z = np.load(D + tag + ".npz", allow_pickle=True)
    return z["labels"].ravel(), {c: sig(z["logits_" + c].ravel()) for c in ["clean"] + C11}


def scores(p, y):
    acc = {c: np.mean((p[c] > 0.5) == y) * 100 for c in p}
    out = {"clean": acc["clean"]}
    out.update({f: np.mean([acc[c] for c in cs]) for f, cs in FAM.items()})
    out["mean11"] = np.mean([acc[c] for c in C11])
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--variants", nargs="+", required=True)
    a = pa.parse_args()
    y, pid = load("pid_encv1agg")
    cols = ["clean", "jpeg", "blur", "noise", "resize", "mean11"]
    head = "| variant | " + " | ".join(f"BCPR {c}" for c in cols) + " | MORD clean | MORD mean11 |"
    print("# BCPR design variants, format-matched control (seed 1; MORD = fused with PiD seed 1)\n")
    print(head)
    print("|" + "---|" * (len(cols) + 3))
    defaults = []
    for i, t in enumerate(["bcpr_encv1agg", "bcpr_encv1agg_s2", "bcpr_encv1agg_s3"]):
        _, b = load(t)
        _, p = load(["pid_encv1agg", "pid_encv1agg_s2", "pid_encv1agg_s3"][i])
        defaults.append((scores(b, y), scores({c: 0.5 * b[c] + 0.5 * p[c] for c in b}, y)))
    d1 = defaults[0]
    print("| default (seed 1) | " + " | ".join(f"{d1[0][c]:.2f}" for c in cols)
          + f" | {d1[1]['clean']:.2f} | {d1[1]['mean11']:.2f} |")
    m = lambda k, c: np.mean([d[k][c] for d in defaults])
    s = lambda k, c: np.std([d[k][c] for d in defaults], ddof=1)
    print("| default (seeds 1-3) | " + " | ".join(f"{m(0, c):.2f} ± {s(0, c):.2f}" for c in cols)
          + f" | {m(1, 'clean'):.2f} ± {s(1, 'clean'):.2f} | {m(1, 'mean11'):.2f} ± {s(1, 'mean11'):.2f} |")
    for v in a.variants:
        _, b = load(f"bcprv_{v}")
        sb, sm = scores(b, y), scores({c: 0.5 * b[c] + 0.5 * pid[c] for c in b}, y)
        print(f"| {v} | " + " | ".join(f"{sb[c]:.2f}" for c in cols) + f" | {sm['clean']:.2f} | {sm['mean11']:.2f} |")


if __name__ == "__main__":
    main()
