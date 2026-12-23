"""Mean +- std over WildRF runs with separately trained branches (resize protocol, lr 4e-4).
Seeds 1-3 form the main summary; the seed-100 run and the reported joint model are listed for reference."""
import glob
import json
import os

import numpy as np

R = os.path.expanduser("~/reviewcode/r2_20261223_wildrf_full/results")
RUNS = {f"seed {s}": f"{R}/wildrf_full_s{s}.json" for s in (1, 2, 3)}
REF = {"seed 100": f"{R}/wildrf_resize_lr4e4_ep96.json", "reported (joint, ep94)": f"{R}/wildrf_ep94.json"}
KEYS = ("PiD", "BCPR", "MORD", "MORD-PiD", "MORD-BCPR")
PLATFORMS = ("Facebook", "Reddit", "Twitter")


def load(path):
    w = json.load(open(path))["wildrf"]
    return w["summary"], w["per_subset"]


def row(name, s):
    return f"| {name} | " + " | ".join(f"{s[k]['mAcc'] * 100:.2f} / {s[k]['mAP'] * 100:.2f}" for k in KEYS) + " |"


print("## WildRF, separately trained branches, resize protocol, lr 4e-4\n")
print("| run | " + " | ".join(KEYS) + " |")
print("|---|" + "---|" * len(KEYS))
got = {}
for name, p in {**RUNS, **REF}.items():
    if os.path.exists(p):
        s, per = load(p)
        got[name] = (s, per)
        print(row(name, s))
seeds = [got[n] for n in RUNS if n in got]
print(f"\nmean +- std over {len(seeds)} seeds (1-3), mAcc / mAP (%):\n")
for k in KEYS:
    a = np.array([s[k]["mAcc"] for s, _ in seeds]) * 100
    p = np.array([s[k]["mAP"] for s, _ in seeds]) * 100
    print(f"- {k}: {a.mean():.1f} +- {a.std(ddof=1):.1f} / {p.mean():.1f} +- {p.std(ddof=1):.1f}  (per seed mAcc: "
          + ", ".join(f"{x:.1f}" for x in a) + ")")
print("\nper-platform Acc, mean over seeds 1-3 (PiD / BCPR / MORD):\n")
for pl in PLATFORMS:
    m = {b: np.mean([per[pl][b][0] for _, per in seeds]) * 100 for b in ("PiD", "BCPR", "MORD")}
    print(f"- {pl}: {m['PiD']:.1f} / {m['BCPR']:.1f} / {m['MORD']:.1f}")
