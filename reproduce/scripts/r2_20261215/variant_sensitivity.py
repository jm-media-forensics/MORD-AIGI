"""Paired three-seed comparison of consequential BCPR design variants.

Default and variant BCPR models are paired by seed and fused with the same-seed
PiD model. Bootstrap intervals are conditional on these three trained seeds;
seed SD is a separate descriptor of training-run variation.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from paired_comparisons import bootstrap_stratified, conditions_from, correct, load


VARIANTS = ("qv005", "noqv", "sp_equal", "pca_image", "pca_fixed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/r2_20261215/variant_sensitivity")
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    original = Path("logits/encctrl_v1_aggr")
    reference = load(original / "bcpr_encv1agg.npz")
    paths, labels, generators = reference["paths"], reference["labels"], reference["gens"]
    conditions = conditions_from(reference)
    subsets = {
        "clean": ["clean"],
        "noise": [c for c in conditions if c.startswith("noise_")],
        "mean_11": [c for c in conditions if c != "clean"],
    }

    raw = {}
    for seed in (1, 2, 3):
        suffix = "" if seed == 1 else f"_s{seed}"
        defaults = load(original / f"bcpr_encv1agg{suffix}.npz", paths)
        pid = load(original / f"pid_encv1agg{suffix}.npz", paths)
        variant_folder = original if seed == 1 else Path(f"logits/r2_variants_s{seed}")
        variants = {name: load(variant_folder / (
            f"bcprv_{name}.npz" if seed == 1 else f"bcprv_{name}_s{seed}.npz"), paths)
            for name in VARIANTS}
        for name, dataset in {"default": defaults, **variants}.items():
            if conditions_from(dataset) != conditions:
                raise ValueError(f"Condition mismatch: {seed}, {name}")
            per_subset = {}
            for subset, selected in subsets.items():
                branch = np.stack([correct(dataset[f"logits_{c}"][:, 0], labels) for c in selected]).mean(axis=0)
                fusion = np.stack([correct(dataset[f"logits_{c}"][:, 0] + pid[f"logits_{c}"][:, 0], labels)
                                   for c in selected]).mean(axis=0)
                per_subset[subset] = {"BCPR": branch, "MORD": fusion}
            raw[(seed, name)] = per_subset

    rng = np.random.default_rng(20261215)
    output = {"n_images": len(labels), "conditions": conditions, "draws": args.draws,
              "models": "seed-paired default BCPR vs variant; same-seed PiD for fusion",
              "comparisons": {}}
    md = ["# Three-seed BCPR sensitivity, paired to default", "",
          "Differences are variant minus default (percentage points). Test-image CIs hold the three trained seeds fixed; seed SD is shown separately.", ""]
    for variant in VARIANTS:
        md += [f"## {variant}", "",
               "| Subset | Model | Difference (pp) | 95% paired image CI (pp) | Per-seed differences (pp) | Seed SD (pp) |",
               "|---|---|---:|---:|---:|---:|"]
        for subset in subsets:
            for model in ("BCPR", "MORD"):
                differences = np.stack([raw[(seed, variant)][subset][model] - raw[(seed, "default")][subset][model]
                                        for seed in (1, 2, 3)])
                per_seed = differences.mean(axis=1) * 100
                per_image = differences.mean(axis=0)
                point = float(per_image.mean() * 100)
                interval = [float(x * 100) for x in bootstrap_stratified(
                    per_image, labels, generators, args.draws, rng)]
                sd = float(per_seed.std(ddof=1))
                output["comparisons"][f"{variant}:{subset}:{model}"] = {
                    "difference_pp": point, "ci95_image_pp": interval,
                    "per_seed_pp": per_seed.tolist(), "seed_sd_pp": sd,
                }
                md.append(f"| {subset} | {model} | {point:+.3f} | [{interval[0]:+.3f}, {interval[1]:+.3f}] | "
                          f"{', '.join(f'{x:+.3f}' for x in per_seed)} | {sd:.3f} |")
        md.append("")
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix(".json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    destination.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
