"""EXP-24 summary (single seed): NPR vs MORD seed 1 in the raw/resize/clean-only cell.
Same alignment and accuracy rule (logit > 0) as r2_20261215/factorial_summary.py;
MORD = BCPR logit + PiD logit > 0. Run from /home/ubuntu/reviewcode."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "r2_20261215")
from paired_comparisons import bootstrap_stratified, correct, load  # noqa: E402
from factorial_summary import aligned_logits, keys_from, tag_path  # noqa: E402

ref = load(tag_path("v1_aggr", "bcpr", 1))
keys = keys_from(ref["paths"])
labels, gens = ref["labels"], ref["gens"]
assert len(keys) == 12800 and len(np.unique(gens)) == 8

npr = correct(aligned_logits("logits/r2_factor_raw_npr/r2_fact_raw_clean_npr_s1.npz", keys, labels), labels)
b = aligned_logits(tag_path("raw_clean", "bcpr", 1), keys, labels)
p = aligned_logits(tag_path("raw_clean", "pid", 1), keys, labels)
mord, bc, pd = correct(b + p, labels), correct(b, labels), correct(p, labels)

rng = np.random.default_rng(20261220)
ci = [float(x * 100) for x in bootstrap_stratified((mord - npr).astype(float), labels, gens, 5000, rng)]
names = ["ADM", "Glide", "Midjourney", "VQDM", "biggan", "sdv1.4", "sdv1.5", "wukong"]
out = {"seed": 1, "n_images": len(keys),
       "acc_pp": {"NPR": npr.mean() * 100, "MORD": mord.mean() * 100,
                  "BCPR": bc.mean() * 100, "PiD": pd.mean() * 100},
       "mord_minus_npr_pp": float((mord - npr).mean() * 100), "ci95_image_pp": ci,
       "per_generator_pp": {}}
for g in np.unique(gens):
    m = gens == g
    out["per_generator_pp"][str(g)] = {
        "NPR": float(npr[m].mean() * 100), "MORD": float(mord[m].mean() * 100),
        "NPR_real": float(npr[m & (labels == 0)].mean() * 100),
        "NPR_fake": float(npr[m & (labels == 1)].mean() * 100)}
out["acc_pp"] = {k: float(v) for k, v in out["acc_pp"].items()}
Path("r2_20261220_npr_factorial/npr_raw_clean_s1.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
