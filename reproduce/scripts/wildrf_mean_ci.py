"""Paired stratified bootstrap 95% CIs for the WildRF three-seed mean (Table 10), over test images.

Each resample draws the same test images (per platform and class) for all three runs, evaluates
every run on it, and averages over the runs, so the CI covers test-set sampling of exactly the
quantity reported in Table 10. Reads the logits saved by ufd_ci.py for the validation-selected
checkpoint of each seed (results/ufd_ci/wildrf_resize_lr4e4_s{1,2,3}_wildrf.npz)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/reviewcode"))
from ufd_ci import metrics  # noqa: E402

B = 500
OUT = "results/ufd_ci/wildrf_resize_lr4e4_mean3"
runs = [np.load(f"results/ufd_ci/wildrf_resize_lr4e4_s{s}_wildrf.npz") for s in (1, 2, 3)]
plats = ["Facebook", "Reddit", "Twitter"]
for p in plats:
    for r in runs[1:]:
        assert np.array_equal(r[f"{p}__y"], runs[0][f"{p}__y"]), p
K = ("BCPR", "PiD", "MORD")


def mean_over_runs(idx):
    """idx: platform -> index array (None = all). Returns {k: (mAcc, mAP)} averaged over platforms and runs."""
    acc = {k: [] for k in K}; ap = {k: [] for k in K}
    for r in runs:
        for p in plats:
            lb, lp, y = r[f"{p}__lb"], r[f"{p}__lp"], r[f"{p}__y"]
            i = idx[p] if idx else slice(None)
            m = metrics(lb[i], lp[i], y[i])
            for k in K:
                acc[k].append(m[k][0]); ap[k].append(m[k][1])
    return {k: (np.mean(acc[k]), np.mean(ap[k])) for k in K}


point = mean_over_runs(None)
rng = np.random.default_rng(0)
boots = {k: [] for k in K}
for _ in range(B):
    idx = {}
    for p in plats:
        y = runs[0][f"{p}__y"]
        idx[p] = np.concatenate([rng.choice(np.where(y == c)[0], size=(y == c).sum(), replace=True) for c in (0, 1)])
    m = mean_over_runs(idx)
    for k in K:
        boots[k].append(m[k])
boots = {k: np.array(v) for k, v in boots.items()}
ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
res = {k: {"mAcc": point[k][0], "mAcc_ci": ci(boots[k][:, 0]), "mAP": point[k][1], "mAP_ci": ci(boots[k][:, 1])} for k in K}
for o in ("PiD", "BCPR"):
    res[f"MORD-{o}"] = {"mAcc": point["MORD"][0] - point[o][0], "mAcc_ci": ci(boots["MORD"][:, 0] - boots[o][:, 0]),
                        "mAP": point["MORD"][1] - point[o][1], "mAP_ci": ci(boots["MORD"][:, 1] - boots[o][:, 1])}
json.dump(res, open(OUT + ".json", "w"), indent=1)
lines = ["## WildRF, mean of seeds 1-3, paired stratified bootstrap over test images (B=500)", "",
         "| | mAcc (%) [95% CI] | mAP (%) [95% CI] |", "|---|---|---|"]
for k, r in res.items():
    lines.append(f"| {k} | {r['mAcc']*100:.2f} [{r['mAcc_ci'][0]*100:.2f}, {r['mAcc_ci'][1]*100:.2f}] | "
                 f"{r['mAP']*100:.2f} [{r['mAP_ci'][0]*100:.2f}, {r['mAP_ci'][1]*100:.2f}] |")
open(OUT + ".md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
