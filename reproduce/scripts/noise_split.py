# -*- coding: utf-8 -*-
"""Real / fake accuracy and AP per condition (default: clean + noise) for BCPR, PiD, MORD and a baseline."""
import argparse
import os

import numpy as np
from sklearn.metrics import average_precision_score

pa = argparse.ArgumentParser()
pa.add_argument("--dir", required=True)
pa.add_argument("--bcpr", required=True)
pa.add_argument("--pid", required=True)
pa.add_argument("--base", required=True)
pa.add_argument("--conditions", default="clean,noise_0.01,noise_0.02,noise_0.05")
a = pa.parse_args()
L = lambda t: np.load(os.path.join(a.dir, f"{t}.npz"))
b, p, n = L(a.bcpr), L(a.pid), L(a.base)
y = b["labels"]
print(f"{'condition':11s} {'model':6s} {'real acc':>9s} {'fake acc':>9s} {'Acc':>6s} {'AP':>6s} {'median logit real/fake':>24s}")
for c in a.conditions.split(","):
    lb, lp, ln = b[f"logits_{c}"][:, 0], p[f"logits_{c}"][:, 0], n[f"logits_{c}"][:, 0]
    for name, s in (("BCPR", lb), ("PiD", lp), ("MORD", lb + lp), ("NPR", ln)):
        pred = s > 0
        prob = 1 / (1 + np.exp(-np.clip(s, -50, 50))) if name != "MORD" else \
            0.5 / (1 + np.exp(-np.clip(lb, -50, 50))) + 0.5 / (1 + np.exp(-np.clip(lp, -50, 50)))
        print(f"{c:11s} {name:6s} {np.mean(~pred[y == 0])*100:9.1f} {np.mean(pred[y == 1])*100:9.1f} "
              f"{np.mean(pred == (y == 1))*100:6.1f} {average_precision_score(y, prob)*100:6.1f} "
              f"{np.median(s[y == 0]):11.2f} / {np.median(s[y == 1]):.2f}")
