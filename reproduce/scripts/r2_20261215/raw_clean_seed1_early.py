"""Read out the finished raw/clean seed-1 branches on the common clean pool."""
import json
from pathlib import Path

import numpy as np

from factorial_summary import aligned_logits, keys_from
from paired_comparisons import bootstrap_stratified, correct, load


def main():
    folder = Path("logits/r2_factor_raw")
    reference = load(folder / "r2_fact_raw_clean_bcpr_s1.npz")
    keys = keys_from(reference["paths"])
    labels, generators = reference["labels"], reference["gens"]
    if len(keys) != 12800 or len(np.unique(generators)) != 8:
        raise ValueError("Unexpected clean test pool")
    bcpr = aligned_logits(folder / "r2_fact_raw_clean_bcpr_s1.npz", keys, labels)
    pid = aligned_logits(folder / "r2_fact_raw_clean_pid_s1.npz", keys, labels)
    rng = np.random.default_rng(20261216)
    values = {"BCPR": correct(bcpr, labels),
              "PiD": correct(pid, labels),
              "MORD_fused": correct(bcpr + pid, labels)}
    output = {"arm": "raw_clean", "seed": 1, "n_images": len(keys),
              "note": "One completed factorial cell; the other seed-1 cells remain in training",
              "results": {}}
    lines = ["# Seed 1 raw-format clean-training preliminary test", "",
             "12,800 clean images (800 real and 800 generated per generator).",
             "This is one of four format × augmentation cells, not the full factorial.", "",
             "| Model | Accuracy (%) | 95% image bootstrap CI (%) |",
             "|---|---:|---:|"]
    for name, score in values.items():
        lo, hi = bootstrap_stratified(score, labels, generators, 5000, rng)
        accuracy = float(score.mean() * 100)
        output["results"][name] = {"accuracy_pp": accuracy,
                                   "ci95_image_pp": [float(lo * 100), float(hi * 100)]}
        lines.append(f"| {name} | {accuracy:.2f} | [{lo*100:.2f}, {hi*100:.2f}] |")
    destination = Path("results/r2_20261215/raw_clean_seed1_early")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix(".json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    destination.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
