# -*- coding: utf-8 -*-
"""
Checklist 0.6: does the new pipeline (dump_logits + fuse_pairs) reproduce the submitted
numbers?
  MORD branches and fusion  vs  ~/MORD-AIGI/results/table5_pooled/robustness_table.csv
  NPR / UnivFD single Acc   vs  the cross-generator values plotted in Fig. 6
Noise rows are expected to differ slightly (the submitted runs drew unseeded noise).

  python selfcheck.py --pairs results/pairs_table5.json --mord_tag mord_s1
"""
import argparse
import csv
import json
import os

FIG6 = {  # cross-generator mean Acc (%) in Fig. 6 / ~/_fig5_2row.py
    "npr": dict(zip(["jpeg_95", "jpeg_85", "jpeg_75", "blur_0.5", "blur_1.0", "blur_2.0", "noise_0.01",
                     "noise_0.02", "noise_0.05", "resize_0.5", "resize_0.7"],
                    [73.61, 72.39, 71.54, 80.97, 84.33, 72.08, 65.02, 55.94, 52.26, 80.60, 78.75])),
    "univfd": dict(zip(["jpeg_95", "jpeg_85", "jpeg_75", "blur_0.5", "blur_1.0", "blur_2.0", "noise_0.01",
                        "noise_0.02", "noise_0.05", "resize_0.5", "resize_0.7"],
                       [75.96, 70.22, 71.74, 76.85, 73.44, 72.32, 70.58, 65.95, 60.12, 74.16, 76.90])),
}


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--pairs", required=True)
    pa.add_argument("--mord_tag", default="mord_s1")
    pa.add_argument("--baselines", default="npr=npr,univfd=univfd",
                    help="comma list of <npz tag>=<npr|univfd> to compare with Fig. 6")
    pa.add_argument("--table5", default=os.path.expanduser("~/MORD-AIGI/results/table5_pooled/robustness_table.csv"))
    a = pa.parse_args()
    rep = json.load(open(a.pairs))["pairs"]
    ref = {r["perturbation"]: r for r in csv.DictReader(open(a.table5))}

    key = f"{a.mord_tag}.bcpr+{a.mord_tag}.pid"
    rows = rep[key]["per_condition"]
    print(f"MORD vs submitted Table 5 (new / submitted, %)")
    print(f"{'condition':11s} {'BCPR Acc':>15s} {'PiD Acc':>15s} {'MORD Acc':>15s} {'MORD AP':>15s}")
    worst = 0.0
    for c, r in rows.items():
        s = ref[c]
        cells = [(r["acc_a"], s["BCPR_Acc"]), (r["acc_b"], s["PiD_Acc"]), (r["acc_f"], s["BMA_Acc"]),
                 (r["ap_f"], s["BMA_AP"])]
        if not c.startswith("noise"):
            worst = max(worst, max(abs(n - float(o)) for n, o in cells))
        print(f"{c:11s} " + " ".join(f"{n*100:6.2f}/{float(o)*100:6.2f}  " for n, o in cells))
    print(f"max |difference| outside the noise rows: {worst*100:.2f} points\n")

    for spec in a.baselines.split(","):
        tag, kind = spec.split("=")
        k = f"{a.mord_tag}.pid+{tag}"
        if k not in rep:
            continue
        diffs = []
        print(f"{tag} single Acc vs Fig. 6 (new / plotted, %)")
        for c, r in rep[k]["per_condition"].items():
            if c in FIG6[kind]:
                diffs.append(abs(r["acc_b"] * 100 - FIG6[kind][c]))
                print(f"  {c:11s} {r['acc_b']*100:6.2f} / {FIG6[kind][c]:6.2f}")
        print(f"  mean |diff| {sum(diffs)/len(diffs):.2f}, max {max(diffs):.2f}")


if __name__ == "__main__":
    main()
