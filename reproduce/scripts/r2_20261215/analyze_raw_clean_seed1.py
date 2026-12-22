"""Inspect the first completed factorial cell by generator, class, and file type."""
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    root = Path("logits/r2_factor_raw")
    a = np.load(root / "r2_fact_raw_clean_bcpr_s1.npz", allow_pickle=False)
    b = np.load(root / "r2_fact_raw_clean_pid_s1.npz", allow_pickle=False)
    for field in ("paths", "labels", "gens", "gen_names"):
        if not np.array_equal(a[field], b[field]):
            raise ValueError(f"Branch outputs are not aligned: {field}")
    labels, gens = a["labels"], a["gens"]
    paths = [str(x) for x in a["paths"]]
    names = [str(x) for x in a["gen_names"]]
    ba = a["logits_clean"][:, 0]
    pi = b["logits_clean"][:, 0]
    prediction = {"BCPR": ba > 0, "PiD": pi > 0, "MORD": ba + pi > 0}
    correct = {name: pred == labels for name, pred in prediction.items()}

    def metrics(mask):
        return {name: round(float(score[mask].mean() * 100), 4)
                for name, score in correct.items()}

    out = {"n": len(labels), "overall": metrics(np.ones(len(labels), dtype=bool)),
           "real": metrics(labels == 0), "fake": metrics(labels == 1),
           "per_generator": {}, "extensions": {}, "complementarity": {}}
    for i, name in enumerate(names):
        group = gens == i
        out["per_generator"][name] = {
            "overall": metrics(group),
            "real": metrics(group & (labels == 0)),
            "fake": metrics(group & (labels == 1)),
        }
        out["extensions"][name] = {
            "real": dict(Counter(Path(paths[j]).suffix.lower() for j in np.flatnonzero(group & (labels == 0)))),
            "fake": dict(Counter(Path(paths[j]).suffix.lower() for j in np.flatnonzero(group & (labels == 1)))),
        }
    bc, pc, fc = correct["BCPR"], correct["PiD"], correct["MORD"]
    out["complementarity"] = {
        "both_correct": int((bc & pc).sum()),
        "bcpr_only_correct": int((bc & ~pc).sum()),
        "pid_only_correct": int((~bc & pc).sum()),
        "both_wrong": int((~bc & ~pc).sum()),
        "fusion_recovers_bcpr_error": int((~bc & fc).sum()),
        "fusion_loses_bcpr_correct": int((bc & ~fc).sum()),
    }
    dest = Path("results/r2_20261215/raw_clean_seed1_analysis.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
