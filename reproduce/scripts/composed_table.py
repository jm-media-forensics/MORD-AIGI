# -*- coding: utf-8 -*-
"""
R1-8: accuracy under composed perturbation chains, mean ± std over seeds, for several methods.
Each --method is name=spec1,spec2,... (one spec per seed); a spec is an npz tag in --dir or a
"+"-joined list of tags whose probabilities are averaged (MORD = bcpr+pid). Also prints, per chain,
the fusion gain of MORD over the better of its two branches (paired per seed).

  python composed_table.py --dir logits/composed_v1_aggr3 --conditions clean,resize_0.5+jpeg_75 \
      --method "PiD=pid_s1,pid_s2,pid_s3" --method "MORD=bcpr_s1+pid_s1,..." --gain MORD=BCPR,PiD
"""
import argparse

import numpy as np

sig = lambda x: 1 / (1 + np.exp(-x))


def accs(d, spec, conds):
    zs = [np.load(f"{d}/{t}.npz", allow_pickle=True) for t in spec.split("+")]
    y = zs[0]["labels"].ravel()
    return {c: np.mean((np.mean([sig(z["logits_" + c].ravel()) for z in zs], 0) > 0.5) == y) * 100 for c in conds}


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--dir", required=True)
    pa.add_argument("--conditions", required=True)
    pa.add_argument("--method", action="append", required=True)
    pa.add_argument("--gain", default=None, help="FUSED=A,B: per-seed gain of FUSED over max(A, B)")
    a = pa.parse_args()
    conds = a.conditions.split(",")
    res = {}
    for m in a.method:
        name, specs = m.split("=", 1)
        res[name] = [accs(a.dir, s, conds) for s in specs.split(",")]
    fmt = lambda v: f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}"
    gcol = []
    if a.gain:
        f, ab = a.gain.split("="); A, B = ab.split(",")
        gcol = [f"{f} − better branch"]
    print("| chain | " + " | ".join(list(res) + gcol) + " |")
    print("|---|" + "---:|" * (len(res) + len(gcol)))
    for c in conds:
        row = [fmt([r[c] for r in rs]) for rs in res.values()]
        if a.gain:
            g = [res[f][i][c] - max(res[A][i][c], res[B][i][c]) for i in range(len(res[f]))]
            row.append(("+" if np.mean(g) >= 0 else "") + fmt(g))
        print(f"| {c} | " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
