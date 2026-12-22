# -*- coding: utf-8 -*-
"""
R1-4: calibration and threshold analysis from dump_logits.py outputs.

For BCPR, PiD, MORD (average of the two branch probabilities) and NPR on the test pool:
ECE (15 equal-width bins on p(fake)), Brier score, NLL and Acc@0.5, on clean images and
averaged over the 11 perturbations, before and after temperature scaling. Temperatures
are fitted per model on the clean validation split (grid search minimising NLL); MORD-TS
averages the temperature-scaled branch probabilities. Also reports Acc of raw MORD at
other fixed thresholds and at the threshold that maximises validation accuracy.

  python calib.py --val logits/v1_val --test logits/encctrl_v1 --bcpr bcpr_encv1 --pid pid_encv1 \
      --npr npr_encv1 --out results/calib_v1_mild.md
"""
import argparse
import os

import numpy as np

PERT = ["jpeg_95", "jpeg_85", "jpeg_75", "blur_0.5", "blur_1.0", "blur_2.0",
        "noise_0.01", "noise_0.02", "noise_0.05", "resize_0.5", "resize_0.7"]


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x.astype(np.float64), -50, 50)))


def nll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    conf = np.where(p >= 0.5, p, 1 - p)
    pred = (p >= 0.5).astype(int)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(np.mean(pred[m] == y[m]) - conf[m].mean())
    return float(e)


def fit_T(logit, y):
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    return float(grid[int(np.argmin([nll(sig(logit / t), y) for t in grid]))])


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--val", required=True)
    pa.add_argument("--test", required=True)
    pa.add_argument("--bcpr", required=True)
    pa.add_argument("--pid", required=True)
    pa.add_argument("--npr", required=True)
    pa.add_argument("--out", required=True)
    a = pa.parse_args()
    L = lambda d, t: np.load(os.path.join(d, f"{t}.npz"))
    vb, vp, vn = L(a.val, a.bcpr), L(a.val, a.pid), L(a.val, a.npr)
    tb, tp, tn = L(a.test, a.bcpr), L(a.test, a.pid), L(a.test, a.npr)
    yv, yt = vb["labels"], tb["labels"]
    g = lambda z, c: z[f"logits_{c}"][:, 0]
    T = {"BCPR": fit_T(g(vb, "clean"), yv), "PiD": fit_T(g(vp, "clean"), yv), "NPR": fit_T(g(vn, "clean"), yv)}

    def probs(c, scaled):
        tb_, tp_, tn_ = g(tb, c), g(tp, c), g(tn, c)
        s = lambda k: T[k] if scaled else 1.0
        pb, pp, pn = sig(tb_ / s("BCPR")), sig(tp_ / s("PiD")), sig(tn_ / s("NPR"))
        return {"BCPR": pb, "PiD": pp, "MORD": 0.5 * pb + 0.5 * pp, "NPR": pn}

    rows = []
    for scaled in (False, True):
        for setname, conds in (("clean", ["clean"]), ("mean of 11 perturbations", PERT)):
            acc = {}
            for c in conds:
                for k, p in probs(c, scaled).items():
                    acc.setdefault(k, []).append((ece(p, yt), np.mean((p - yt) ** 2), nll(p, yt), np.mean((p >= 0.5) == yt)))
            for k, v in acc.items():
                e, b, n, ac = np.mean(v, axis=0)
                rows.append(f"| {'TS' if scaled else 'raw'} | {setname} | {k} | {e:.3f} | {b:.3f} | {n:.3f} | {ac*100:.2f} |")

    # threshold analysis for raw MORD (average of the two branch probabilities)
    pv = 0.5 * sig(g(vb, "clean")) + 0.5 * sig(g(vp, "clean"))
    grid = np.linspace(0.05, 0.95, 91)
    t_val = float(grid[int(np.argmax([np.mean((pv >= t) == yv) for t in grid]))])
    thr_rows = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, t_val):
        clean = np.mean((probs("clean", False)["MORD"] >= t) == yt) * 100
        m11 = np.mean([np.mean((probs(c, False)["MORD"] >= t) == yt) for c in PERT]) * 100
        thr_rows.append(f"| {t:.2f}{' (val-selected)' if t == t_val else ''} | {clean:.2f} | {m11:.2f} |")

    md = [f"# Calibration ({a.test}; temperatures fitted on {a.val}, clean)", "",
          "Temperatures: " + ", ".join(f"{k} T={v:.2f}" for k, v in T.items()), "",
          "| probabilities | test set | model | ECE | Brier | NLL | Acc@0.5 (%) |", "|---|---|---|---:|---:|---:|---:|",
          *rows, "", "## MORD (raw) accuracy vs decision threshold", "",
          "| threshold | clean Acc (%) | mean-11 Acc (%) |", "|---|---:|---:|", *thr_rows]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
