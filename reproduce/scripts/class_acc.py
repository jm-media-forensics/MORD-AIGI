# -*- coding: utf-8 -*-
"""
Real-class and fake-class accuracy of each branch, original pool vs an encoded pool.
In v1 the real images are the very same files (symlinks), so any change must come from
the fake images being stored as JPEG instead of PNG.

  python class_acc.py --a logits/table5_pool_cap800 --b logits/encctrl_v1 --tags mord_joint=mord_s1 bcpr_s1 pid_s1 npr
"""
import argparse
import os

import numpy as np


def branches(path):
    d = np.load(path)
    cols = ["bcpr", "pid"] if str(d["kind"]) == "mord" else [""]
    return d, cols


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--a", required=True, help="logit dir, original pool")
    pa.add_argument("--b", required=True, help="logit dir, encoded pool")
    pa.add_argument("--tags", nargs="+", required=True, help="tagB[=tagA] (tag in --b [= tag in --a])")
    pa.add_argument("--conditions", default="clean,jpeg_95,blur_1.0,resize_0.5")
    a = pa.parse_args()
    print(f"{'model':16s} {'condition':10s} {'real acc A->B':>16s} {'fake acc A->B':>16s}")
    for spec in a.tags:
        tb, ta = (spec.split("=") + [spec])[:2]
        da, cols = branches(os.path.join(a.a, f"{ta}.npz"))
        db, _ = branches(os.path.join(a.b, f"{tb}.npz"))
        ya, yb = da["labels"], db["labels"]
        for j, col in enumerate(cols):
            for c in a.conditions.split(","):
                la, lb = da[f"logits_{c}"][:, j], db[f"logits_{c}"][:, j]
                ra, fa = np.mean(la[ya == 0] <= 0) * 100, np.mean(la[ya == 1] > 0) * 100
                rb, fb = np.mean(lb[yb == 0] <= 0) * 100, np.mean(lb[yb == 1] > 0) * 100
                name = f"{tb}{'.' + col if col else ''}"
                print(f"{name:16s} {c:10s} {ra:6.1f} -> {rb:6.1f}   {fa:6.1f} -> {fb:6.1f}")


if __name__ == "__main__":
    main()
