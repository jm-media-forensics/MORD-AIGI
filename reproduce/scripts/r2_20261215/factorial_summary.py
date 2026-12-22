"""Analyze the predeclared 2x2 clean-accuracy format-by-augmentation factorial.

All four arms use the same training image identities, 50-epoch branch training,
three seeds, and the same 12,800 test image identities. Format changes both
training and evaluation encodings; the analysis does not isolate train-only
from test-only format effects. The historical 200-epoch GenImage result is not
one of these matched factorial cells.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from paired_comparisons import bootstrap_stratified, correct, load


ARMS = ("raw_clean", "raw_aggr", "v1_clean", "v1_aggr")


def keys_from(paths):
    keys = []
    for path in paths:
        parts = Path(str(path)).parts
        keys.append((parts[-3], parts[-2], Path(parts[-1]).stem))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate generator/class/stem identities")
    return keys


def aligned_logits(path, reference_keys, reference_labels):
    data = load(path)
    keys = keys_from(data["paths"])
    where = {key: index for index, key in enumerate(keys)}
    if set(where) != set(reference_keys):
        raise ValueError(f"Different test image identities: {path}")
    order = np.array([where[key] for key in reference_keys])
    if not np.array_equal(data["labels"][order], reference_labels):
        raise ValueError(f"Class labels differ: {path}")
    return data["logits_clean"][order, 0]


def tag_path(arm, branch, seed):
    if arm == "v1_aggr":
        suffix = "" if seed == 1 else f"_s{seed}"
        return Path("logits/encctrl_v1_aggr") / f"{branch}_encv1agg{suffix}.npz"
    folder = "logits/r2_factor_raw" if arm.startswith("raw_") else "logits/r2_factor_v1_clean"
    return Path(folder) / f"r2_fact_{arm}_{branch}_s{seed}.npz"


def describe(values, labels, generators, draws, rng):
    per_seed = values.mean(axis=1) * 100
    per_image = values.mean(axis=0)
    return {
        "mean_pp": float(per_image.mean() * 100),
        "ci95_image_pp": [float(x * 100) for x in bootstrap_stratified(
            per_image, labels, generators, draws, rng)],
        "per_seed_pp": per_seed.tolist(),
        "seed_sd_pp": float(per_seed.std(ddof=1)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/r2_20261215/factorial_summary")
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    reference = load(tag_path("v1_aggr", "bcpr", 1))
    keys = keys_from(reference["paths"])
    labels, generators = reference["labels"], reference["gens"]
    if len(keys) != 12800 or len(np.unique(generators)) != 8:
        raise ValueError("Unexpected factorial test pool")

    accuracy = {}
    for arm in ARMS:
        per_seed = []
        for seed in (1, 2, 3):
            bcpr = aligned_logits(tag_path(arm, "bcpr", seed), keys, labels)
            pid = aligned_logits(tag_path(arm, "pid", seed), keys, labels)
            per_seed.append(correct(bcpr + pid, labels))
        accuracy[arm] = np.stack(per_seed)

    effects = {
        "format_at_clean_training": accuracy["v1_clean"] - accuracy["raw_clean"],
        "format_at_aggressive_training": accuracy["v1_aggr"] - accuracy["raw_aggr"],
        "augmentation_on_raw": accuracy["raw_aggr"] - accuracy["raw_clean"],
        "augmentation_on_v1": accuracy["v1_aggr"] - accuracy["v1_clean"],
    }
    effects["format_main_effect"] = (effects["format_at_clean_training"] +
                                     effects["format_at_aggressive_training"]) / 2
    effects["augmentation_main_effect"] = (effects["augmentation_on_raw"] +
                                           effects["augmentation_on_v1"]) / 2
    effects["interaction"] = effects["augmentation_on_v1"] - effects["augmentation_on_raw"]

    rng = np.random.default_rng(20261215)
    output = {"n_images": len(keys), "draws": args.draws,
              "design": "Raw vs V1 JPEG-matched format x clean-only vs aggressive augmentation, 50 epochs, 3 seeds",
              "arms": {}, "effects": {}}
    md = ["# Matched 2x2 factorial: clean GenImage accuracy", "",
          "All arms use the same 50-epoch schedule and 12,800 test image identities. Format is changed on both train and test. The historical 200-epoch result is not a factorial cell.", "",
          "| Arm | Mean accuracy (%) | Seed SD (pp) | 95% paired image CI (%) | Per-seed accuracies (%) |",
          "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        d = describe(accuracy[arm], labels, generators, args.draws, rng)
        output["arms"][arm] = d
        ci = d["ci95_image_pp"]
        md.append(f"| {arm} | {d['mean_pp']:.2f} | {d['seed_sd_pp']:.2f} | "
                  f"[{ci[0]:.2f}, {ci[1]:.2f}] | "
                  f"{', '.join(f'{x:.2f}' for x in d['per_seed_pp'])} |")
    md += ["", "| Effect | Difference (pp) | Seed SD (pp) | 95% paired image CI (pp) | Per-seed differences (pp) |",
           "|---|---:|---:|---:|---:|"]
    for name, values in effects.items():
        d = describe(values, labels, generators, args.draws, rng)
        output["effects"][name] = d
        ci = d["ci95_image_pp"]
        md.append(f"| {name} | {d['mean_pp']:+.2f} | {d['seed_sd_pp']:.2f} | "
                  f"[{ci[0]:+.2f}, {ci[1]:+.2f}] | "
                  f"{', '.join(f'{x:+.2f}' for x in d['per_seed_pp'])} |")
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix(".json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    destination.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
