"""Summarize the symmetric final-processing control over three seed pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from paired_comparisons import bootstrap_stratified, correct, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/r2_20261215/symmetric_summary")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--logits-folder", default=None)
    parser.add_argument("--prefix", default="r2_sym")
    args = parser.parse_args()
    first_folder = Path(args.logits_folder) if args.logits_folder else Path("logits/r2_sym_aggr_s1")
    reference = load(first_folder / f"{args.prefix}_bcpr_s1.npz")
    paths, labels, generators = reference["paths"], reference["labels"], reference["gens"]
    conditions = [str(x) for x in reference["conditions"]]
    if len(labels) != 12800 or len(conditions) != 12:
        raise ValueError("Unexpected symmetric test pool")
    scores = {method: [] for method in ("BCPR", "PiD", "MORD")}
    for seed in (1, 2, 3):
        folder = Path(args.logits_folder) if args.logits_folder else Path(
            "logits/r2_sym_aggr_s1" if seed == 1 else "logits/r2_sym_aggr_s23")
        bcpr = load(folder / f"{args.prefix}_bcpr_s{seed}.npz", paths)
        pid = load(folder / f"{args.prefix}_pid_s{seed}.npz", paths)
        per_seed = {method: [] for method in scores}
        for condition in conditions:
            b = bcpr[f"logits_{condition}"][:, 0]
            p = pid[f"logits_{condition}"][:, 0]
            per_seed["BCPR"].append(correct(b, labels))
            per_seed["PiD"].append(correct(p, labels))
            per_seed["MORD"].append(correct(b + p, labels))
        for method in scores:
            scores[method].append(per_seed[method])
    scores = {method: np.asarray(value) for method, value in scores.items()}
    output = {"n_images": len(labels), "conditions": conditions, "results": {}}
    encoding = ("V1-paired JPEG quantization tables and chroma subsampling" if args.prefix == "r2_symtab"
                else "JPEG QF95 4:2:0")
    md = ["# Symmetric final-processing control, three seeds", "",
          f"Both classes: RGB decode, tile-if-small, 256x256 bilinear resize, {encoding}.",
          "Earlier compression/acquisition histories remain different.", "",
          "| Subset | Model | Mean accuracy (%) | Seed SD (pp) | 95% image CI (%) | Per-seed accuracies (%) |",
          "|---|---|---:|---:|---:|---:|"]
    rng = np.random.default_rng(20261215)
    for subset, selected in (("clean", [0]), ("mean_11", list(range(1, 12)))):
        for method in scores:
            per_image = scores[method][:, selected, :].mean(axis=(0, 1))
            per_seed = scores[method][:, selected, :].mean(axis=(1, 2)) * 100
            mean = float(per_image.mean() * 100)
            sd = float(per_seed.std(ddof=1))
            interval = [float(x * 100) for x in bootstrap_stratified(
                per_image, labels, generators, args.draws, rng)]
            output["results"][f"{subset}:{method}"] = {
                "mean_pct": mean, "seed_sd_pp": sd, "image_ci95_pct": interval,
                "per_seed_pct": per_seed.tolist(),
            }
            md.append(f"| {subset} | {method} | {mean:.2f} | {sd:.2f} | "
                      f"[{interval[0]:.2f}, {interval[1]:.2f}] | "
                      f"{', '.join(f'{x:.2f}' for x in per_seed)} |")
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix(".json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    target.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
