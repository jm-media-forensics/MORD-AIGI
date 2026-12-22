"""Error correlation between the BCPR and PiD branches: joint (original) vs separately trained runs.

Reads the per-image logits saved by ufd_ci.py; no inference. For every run and benchmark, per subset:
  phi       Pearson correlation of the two error indicators (threshold 0 on the logit)
  co_err    P(both wrong) / (P(BCPR wrong) * P(PiD wrong)); 1 = independent errors
  disagree  fraction of images on which the two branches predict different labels
  r_logit   Pearson correlation of the two logits within each class (mean over the two classes)
  gain      MORD mAcc - max(BCPR, PiD) mAcc
Subset values are averaged over subsets (as mAcc in the paper); NaN subsets (no errors) are skipped."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/reviewcode"))
from ufd_ci import metrics  # noqa: E402

R = "results"
RUNS = {
    "ufd": [("joint s100", f"{R}/ufd_ci/last_epoch_ufd.npz")]
    + [(f"separate s{s}", f"{R}/progan_independent/independent_s{s}_ufd.npz") for s in (100, 1, 2, 3)],
    "selfsyn": [("joint s100", f"{R}/ufd_ci/last_epoch_selfsyn.npz")]
    + [(f"separate s{s}", f"{R}/progan_independent/independent_s{s}_selfsyn.npz") for s in (100, 1, 2, 3)],
    "wildrf": [("joint s100", f"{R}/ufd_ci/wildrf_ep94_wildrf.npz"),
               ("separate s100", f"{R}/ufd_ci/wildrf_resize_lr4e4_ep96_wildrf.npz")]
    + [(f"separate s{s}", f"{R}/ufd_ci/wildrf_resize_lr4e4_s{s}_wildrf.npz") for s in (1, 2, 3)],
}


def corr(a, b):
    a = a.astype(float); b = b.astype(float)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def stats(lb, lp, y):
    eb, ep = (lb > 0) != y, (lp > 0) != y
    pb, pp = eb.mean(), ep.mean()
    co = (eb & ep).mean() / (pb * pp) if pb > 0 and pp > 0 else np.nan
    r = np.nanmean([corr(lb[y == c], lp[y == c]) for c in (0, 1)])
    m = metrics(lb, lp, y)
    return dict(phi=corr(eb, ep), co_err=co, disagree=float(((lb > 0) != (lp > 0)).mean()), r_logit=r,
                acc_b=m["BCPR"][0], acc_p=m["PiD"][0], acc_m=m["MORD"][0])


KEYS = ("phi", "co_err", "disagree", "r_logit")
for bench, runs in RUNS.items():
    print(f"\n## {bench}\n")
    print("| run | BCPR | PiD | MORD | gain | phi | co-err | disagree | r(logit) |")
    print("|---|---|---|---|---|---|---|---|---|")
    sep = []
    for tag, f in runs:
        if not os.path.exists(f):
            print(f"| {tag} | missing {f} |"); continue
        d = np.load(f)
        subs = sorted({k.split("__")[0] for k in d.files})
        per = [stats(d[f"{s}__lb"], d[f"{s}__lp"], d[f"{s}__y"].astype(int)) for s in subs]
        avg = {k: float(np.nanmean([p[k] for p in per])) for k in per[0]}
        gain = avg["acc_m"] - max(avg["acc_b"], avg["acc_p"])
        print(f"| {tag} | {avg['acc_b']*100:.2f} | {avg['acc_p']*100:.2f} | {avg['acc_m']*100:.2f} | {gain*100:+.2f} | "
              + " | ".join(f"{avg[k]:.3f}" for k in KEYS) + " |")
        if tag.startswith("separate"):
            sep.append(avg)
    if sep:
        print("| separate mean±sd | | | | | " + " | ".join(
            f"{np.mean([s[k] for s in sep]):.3f}±{np.std([s[k] for s in sep], ddof=1):.3f}" for k in KEYS) + " |")
