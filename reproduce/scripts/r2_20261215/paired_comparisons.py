"""Paired image-bootstrap comparisons for Tables 11 and 12, with seed spread separate.

The 11 perturbations of each image stay together. Each bootstrap resamples
images within generator and true-class strata; the three trained seed pairs are
held fixed. Consequently the CI measures test-image sampling conditional on
these trained models, whereas the reported SD measures seed variability.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path, expected_paths=None):
    data = np.load(path, allow_pickle=False)
    paths = data["paths"]
    if expected_paths is not None and not np.array_equal(paths, expected_paths):
        raise ValueError(f"Evaluation image order differs: {path}")
    return data


def conditions_from(data):
    return [str(c) for c in data["conditions"]]


def correct(logits, labels):
    return ((logits > 0).astype(np.int8) == labels).astype(np.float64)


def bootstrap_stratified(values, labels, generators, draws, rng):
    result = np.zeros(draws, dtype=np.float64)
    n = len(values)
    for generator in np.unique(generators):
        for label in (0, 1):
            group = values[(generators == generator) & (labels == label)]
            if not len(group):
                continue
            sample = rng.integers(0, len(group), size=(draws, len(group)))
            result += group[sample].sum(axis=1) / n
    return np.percentile(result, [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits", default="logits/encctrl_v1_aggr")
    parser.add_argument("--out", default="results/r2_20261215/paired_comparisons")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261215)
    args = parser.parse_args()
    folder = Path(args.logits)
    names = {
        1: ("bcpr_encv1agg", "pid_encv1agg", "npr_encv1agg", "univfd_encv1agg_s1"),
        2: ("bcpr_encv1agg_s2", "pid_encv1agg_s2", "npr_encv1agg_s2", "univfd_encv1agg_s2"),
        3: ("bcpr_encv1agg_s3", "pid_encv1agg_s3", "npr_encv1agg_s3", "univfd_encv1agg_s3"),
    }
    first = load(folder / (names[1][0] + ".npz"))
    paths = first["paths"]
    labels, generators = first["labels"], first["gens"]
    conditions = conditions_from(first)
    if len(np.unique(generators)) != 8 or len(labels) != 12800 or len(conditions) != 12:
        raise ValueError("Unexpected evaluation pool size or conditions")
    for generator in np.unique(generators):
        for label in (0, 1):
            if np.sum((generators == generator) & (labels == label)) != 800:
                raise ValueError("Unequal generator/class counts")

    # Seed, condition, image arrays; the same base images occur in every condition.
    scores = {method: [] for method in ("MORD", "UnivFD", "PiD+NPR")}
    for seed, tags in names.items():
        bcpr, pid, npr, univfd = [load(folder / (tag + ".npz"), paths) for tag in tags]
        for dataset in (bcpr, pid, npr, univfd):
            if conditions_from(dataset) != conditions or not np.array_equal(dataset["labels"], labels):
                raise ValueError(f"Conditions or labels differ at seed {seed}")
        per_method = {method: [] for method in scores}
        for condition in conditions:
            b = bcpr[f"logits_{condition}"][:, 0]
            p = pid[f"logits_{condition}"][:, 0]
            n = npr[f"logits_{condition}"][:, 0]
            u = univfd[f"logits_{condition}"][:, 0]
            per_method["MORD"].append(correct(b + p, labels))
            per_method["PiD+NPR"].append(correct(p + n, labels))
            per_method["UnivFD"].append(correct(u, labels))
        for method in scores:
            scores[method].append(per_method[method])
    scores = {method: np.asarray(values) for method, values in scores.items()}

    rng = np.random.default_rng(args.bootstrap_seed)
    report = {
        "protocol": "format-matched V1, aggressive augmentation, same 12800 base images per condition",
        "bootstrap": f"{args.draws} paired generator/class-stratified image resamples; three trained seed pairs fixed",
        "n_images": len(labels), "conditions": conditions, "comparisons": {},
    }
    markdown = ["# Paired comparisons for format-matched Tables 11 and 12", "",
                "CI: test-image sampling conditional on these three model seeds; SD: variation across training seeds.", ""]
    for subset, indices in (("clean", [0]), ("mean_11_perturbations", list(range(1, 12)))):
        markdown += [f"## {subset}", "",
                     "| Comparison | Difference (pp) | 95% paired image CI (pp) | Per-seed differences (pp) | Seed SD (pp) |",
                     "|---|---:|---:|---:|---:|"]
        for baseline in ("UnivFD", "PiD+NPR"):
            a = scores["MORD"][:, indices, :].mean(axis=1)
            b = scores[baseline][:, indices, :].mean(axis=1)
            per_seed = (a - b).mean(axis=1) * 100
            per_image = (a - b).mean(axis=0)
            point = float(per_image.mean() * 100)
            interval = [float(x * 100) for x in bootstrap_stratified(
                per_image, labels, generators, args.draws, rng)]
            sd = float(per_seed.std(ddof=1))
            report["comparisons"][f"{subset}:MORD-{baseline}"] = {
                "difference_pp": point, "ci95_image_pp": interval,
                "per_seed_pp": per_seed.tolist(), "seed_sd_pp": sd,
                "mord_accuracy_per_seed_pct": (a.mean(axis=1) * 100).tolist(),
                "baseline_accuracy_per_seed_pct": (b.mean(axis=1) * 100).tolist(),
            }
            markdown.append(f"| MORD - {baseline} | {point:+.3f} | [{interval[0]:+.3f}, {interval[1]:+.3f}] | "
                            f"{', '.join(f'{x:+.3f}' for x in per_seed)} | {sd:.3f} |")
        markdown.append("")
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    target.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print("\n".join(markdown))


if __name__ == "__main__":
    main()
