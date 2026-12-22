# -*- coding: utf-8 -*-
"""
Per-generator accuracy of single branches, MORD (BCPR+PiD probability averaging) and
other detectors for one condition, from dump_logits.py output.

  python per_gen.py --dir logits/encctrl_v1 --bcpr bcpr_encv1 --pid pid_encv1 --others npr_encv1 --condition clean
"""
import argparse
import os

import numpy as np


def load(d, tag, cond):
    z = np.load(os.path.join(d, f"{tag}.npz"))
    return z[f"logits_{cond}"], z["labels"], z["gens"], [str(g) for g in z["gen_names"]]


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--dir", required=True)
    pa.add_argument("--bcpr", required=True, help="tag, or tag.bcpr for a two-branch file")
    pa.add_argument("--pid", required=True)
    pa.add_argument("--others", nargs="*", default=[])
    pa.add_argument("--condition", default="clean")
    a = pa.parse_args()

    def branch(spec):
        tag, _, col = spec.partition(".")
        L, y, g, names = load(a.dir, tag, a.condition)
        return L[:, {"": 0, "bcpr": 0, "pid": 1}[col]], y, g, names

    lb, y, g, names = branch(a.bcpr)
    lp = branch(a.pid)[0]
    cols = {"BCPR": lb > 0, "PiD": lp > 0, "MORD": (lb + lp) > 0}
    for o in a.others:
        cols[o] = branch(o)[0] > 0
    print(f"{'generator':24s} " + " ".join(f"{k:>10s}" for k in cols))
    accs = {k: [] for k in cols}
    for gi, name in enumerate(names):
        m = g == gi
        row = []
        for k, p in cols.items():
            acc = np.mean(p[m].astype(int) == y[m]) * 100
            accs[k].append(acc)
            row.append(acc)
        print(f"{name:24s} " + " ".join(f"{v:10.1f}" for v in row))
    print(f"{'mean':24s} " + " ".join(f"{np.mean(v):10.1f}" for v in accs.values()))


if __name__ == "__main__":
    main()
