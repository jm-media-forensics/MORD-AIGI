# -*- coding: utf-8 -*-
"""
Epoch-to-epoch variation of the paper's UFD model (epochs 40-49 and last): reads the
ufd_ci.py outputs in results/epoch_scan/ and prints, for BCPR / PiD / MORD, the UFD mAcc and mAP
of every checkpoint, their mean, std and range, and the per-subset accuracy spread (which
generator subsets move most between epochs).
"""
import json
import os

import numpy as np

D = "results/epoch_scan"
tags = [f"ep{e}" for e in range(40, 50)] + ["eplast"]
rows, sub = [], {}
for t in tags:
    p = os.path.join(D, f"{t}.json")
    if not os.path.exists(p):
        continue
    j = json.load(open(p))["ufd"]
    ps = j["per_subset"]
    r = {"tag": t}
    for b in ("BCPR", "PiD", "MORD"):
        accs = [float(ps[n][b][0]) for n in ps]
        aps = [float(ps[n][b][1]) for n in ps]
        r[b] = (np.mean(accs) * 100, np.mean(aps) * 100)
        for n, a in zip(ps, accs):
            sub.setdefault((b, n), []).append(a * 100)
    rows.append(r)

print("| checkpoint | BCPR mAcc | BCPR mAP | PiD mAcc | PiD mAP | MORD mAcc | MORD mAP |")
print("|---|---:|---:|---:|---:|---:|---:|")
for r in rows:
    print(f"| {r['tag']} | " + " | ".join(f"{r[b][0]:.2f} | {r[b][1]:.2f}" for b in ("BCPR", "PiD", "MORD")) + " |")
for name, f in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1)), ("max-min", np.ptp)):
    print(f"| **{name}** | " + " | ".join(f"{f([r[b][0] for r in rows]):.2f} | {f([r[b][1] for r in rows]):.2f}"
                                       for b in ("BCPR", "PiD", "MORD")) + " |")
print("\nPer-subset accuracy range (max-min over checkpoints), largest first, MORD and BCPR")
for b in ("BCPR", "MORD"):
    spans = sorted(((np.ptp(v), n, np.mean(v)) for (bb, n), v in sub.items() if bb == b), reverse=True)
    print(f"{b}: " + ", ".join(f"{n} {s:.1f} (mean {m:.1f})" for s, n, m in spans[:6]))
