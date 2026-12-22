"""Preliminary seed-1 readout of the matched format x augmentation factorial."""
import argparse
import json
from pathlib import Path

import numpy as np

from factorial_summary import ARMS, aligned_logits, keys_from, tag_path
from paired_comparisons import bootstrap_stratified, correct, load


def seed1_path(arm, branch):
    if arm == "v1_aggr":
        return Path("logits/r2_factor_v1aggr_cloud_seed1") / f"{branch}_encv1agg.npz"
    return tag_path(arm, branch, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/r2_20261215/factorial_seed1")
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()

    reference = load(seed1_path("v1_aggr", "bcpr"))
    keys = keys_from(reference["paths"])
    labels, generators = reference["labels"], reference["gens"]
    if len(keys) != 12800 or len(np.unique(generators)) != 8:
        raise ValueError("Unexpected factorial test pool")

    accuracy = {}
    for arm in ARMS:
        bcpr = aligned_logits(seed1_path(arm, "bcpr"), keys, labels)
        pid = aligned_logits(seed1_path(arm, "pid"), keys, labels)
        accuracy[arm] = correct(bcpr + pid, labels)
    effects = {
        "format_at_clean_training": accuracy["v1_clean"] - accuracy["raw_clean"],
        "format_at_aggressive_training": accuracy["v1_aggr"] - accuracy["raw_aggr"],
        "augmentation_on_raw": accuracy["raw_aggr"] - accuracy["raw_clean"],
        "augmentation_on_v1": accuracy["v1_aggr"] - accuracy["v1_clean"],
    }
    effects["format_main_effect"] = (
        effects["format_at_clean_training"] + effects["format_at_aggressive_training"]
    ) / 2
    effects["augmentation_main_effect"] = (
        effects["augmentation_on_raw"] + effects["augmentation_on_v1"]
    ) / 2
    effects["interaction"] = (
        effects["augmentation_on_v1"] - effects["augmentation_on_raw"]
    )

    rng = np.random.default_rng(20261216)

    def summarize(values):
        lo, hi = bootstrap_stratified(values, labels, generators, args.draws, rng)
        return {"mean_pp": float(values.mean() * 100),
                "ci95_image_pp": [float(lo * 100), float(hi * 100)]}

    output = {
        "seed": 1, "n_images": len(keys), "draws": args.draws,
        "note": "Preliminary single-seed readout; seed variability pending seeds 2-3",
        "arms": {arm: summarize(values) for arm, values in accuracy.items()},
        "effects": {name: summarize(values) for name, values in effects.items()},
    }
    lines = ["# Format x augmentation factorial: seed 1 preliminary result", "",
             "Same 12,800 clean test image identities across four cells."
             " Seed variability requires seeds 2 and 3.", "",
             "| Arm | Accuracy (%) | 95% paired image CI (%) |",
             "|---|---:|---:|"]
    for arm, d in output["arms"].items():
        lo, hi = d["ci95_image_pp"]
        lines.append(f"| {arm} | {d['mean_pp']:.2f} | [{lo:.2f}, {hi:.2f}] |")
    lines += ["", "| Effect | Difference (pp) | 95% paired image CI (pp) |",
              "|---|---:|---:|"]
    for name, d in output["effects"].items():
        lo, hi = d["ci95_image_pp"]
        lines.append(f"| {name} | {d['mean_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
