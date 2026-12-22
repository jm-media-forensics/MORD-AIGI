# -*- coding: utf-8 -*-
"""Per-generator real / fake accuracy of MORD (BCPR+PiD) and a baseline for one condition."""
import argparse
import os

import numpy as np

pa = argparse.ArgumentParser()
pa.add_argument("--dir", required=True)
pa.add_argument("--bcpr", required=True)
pa.add_argument("--pid", required=True)
pa.add_argument("--base", required=True)
pa.add_argument("--condition", default="clean")
a = pa.parse_args()
L = lambda t: np.load(os.path.join(a.dir, f"{t}.npz"))
b, p, n = L(a.bcpr), L(a.pid), L(a.base)
y, g = b["labels"], b["gens"]
c = a.condition
mord = (b[f"logits_{c}"][:, 0] + p[f"logits_{c}"][:, 0]) > 0
base = n[f"logits_{c}"][:, 0] > 0
print(f"{'generator':24s} {'MORD real':>9s} {'MORD fake':>9s} {'base real':>9s} {'base fake':>9s}")
for i, name in enumerate(b["gen_names"]):
    r, f = (g == i) & (y == 0), (g == i) & (y == 1)
    print(f"{str(name):24s} {np.mean(~mord[r])*100:9.1f} {np.mean(mord[f])*100:9.1f} "
          f"{np.mean(~base[r])*100:9.1f} {np.mean(base[f])*100:9.1f}")
