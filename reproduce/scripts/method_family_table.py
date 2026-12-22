# -*- coding: utf-8 -*-
"""
Per-family accuracy (clean, JPEG, blur, noise, resize, mean of 11) over seeds, for the
format-matched control table. Each --method is name=tag1,tag2,... where a tag is one npz in --dir,
or a "+"-joined list of npz tags whose probabilities are averaged (e.g. MORD = bcpr+pid).

  python method_family_table.py --dir logits/encctrl_v1_aggr \
      --method "MORD=bcpr_encv1agg+pid_encv1agg,bcpr_encv1agg_s2+pid_encv1agg_s2,bcpr_encv1agg_s3+pid_encv1agg_s3" \
      --method "FreqNet=freqnet_encv1agg_s1,freqnet_encv1agg_s2,freqnet_encv1agg_s3"
"""
import argparse

import numpy as np

FAM = {"clean": ["clean"], "jpeg": ["jpeg_95", "jpeg_85", "jpeg_75"], "blur": ["blur_0.5", "blur_1.0", "blur_2.0"],
       "noise": ["noise_0.01", "noise_0.02", "noise_0.05"], "resize": ["resize_0.5", "resize_0.7"]}
C11 = sum([v for k, v in FAM.items() if k != "clean"], [])
sig = lambda x: 1 / (1 + np.exp(-x))


def run_scores(d, spec):
    zs = [np.load(f"{d}/{t}.npz", allow_pickle=True) for t in spec.split("+")]
    y = zs[0]["labels"].ravel()
    acc = {c: np.mean((np.mean([sig(z["logits_" + c].ravel()) for z in zs], 0) > 0.5) == y) * 100
           for c in ["clean"] + C11}
    out = {f: np.mean([acc[c] for c in cs]) for f, cs in FAM.items()}
    out["mean11"] = np.mean([acc[c] for c in C11])
    out.update({c: acc[c] for c in C11})
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--dir", required=True)
    pa.add_argument("--method", action="append", required=True)
    a = pa.parse_args()
    cols = list(FAM) + ["mean11"]
    print("| method | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * len(cols))
    per = {}
    for m in a.method:
        name, specs = m.split("=", 1)
        rs = [run_scores(a.dir, s) for s in specs.split(",")]
        per[name] = rs
        cell = lambda k: f"{np.mean([r[k] for r in rs]):.2f} ± {np.std([r[k] for r in rs], ddof=1):.2f}" if len(rs) > 1 \
            else f"{rs[0][k]:.2f}"
        print(f"| {name} | " + " | ".join(cell(k) for k in cols) + " |")
    print("\nPer condition (mean over runs)\n")
    print("| condition | " + " | ".join(per) + " |")
    print("|---|" + "---:|" * len(per))
    for c in C11:
        print(f"| {c} | " + " | ".join(f"{np.mean([r[c] for r in rs]):.2f}" for rs in per.values()) + " |")


if __name__ == "__main__":
    main()
