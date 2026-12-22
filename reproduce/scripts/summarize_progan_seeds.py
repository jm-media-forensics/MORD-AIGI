"""Summarize seed-to-seed variation from ufd_ci.py result JSON files."""
import argparse
import json
import os
import statistics


def fmt(values):
    values = [100 * x for x in values]
    return f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.seeds) < 2:
        parser.error("at least two seeds are needed for a sample standard deviation")
    reports = []
    for seed in args.seeds:
        path = os.path.join(args.dir, f"independent_s{seed}.json")
        with open(path, encoding="utf-8") as f:
            reports.append(json.load(f))

    lines = ["# Independent ProGAN branch training", "",
             f"Seeds: {', '.join(map(str, args.seeds))}. Values are mean ± sample SD across training seeds;",
             "these are distinct from the within-seed image bootstrap CIs in the individual reports.", ""]
    for dataset in ("ufd", "selfsyn"):
        lines += [f"## {dataset}", "", "| Method | mAcc (%) | mAP (%) |", "|---|---:|---:|"]
        for method in ("PiD", "BCPR", "MORD", "MORD-PiD", "MORD-BCPR"):
            summaries = [report[dataset]["summary"][method] for report in reports]
            lines.append(f"| {method} | {fmt(s['mAcc'] for s in summaries)} | "
                         f"{fmt(s['mAP'] for s in summaries)} |")
        lines += ["", "Per-seed mAcc (%):", "", "| Seed | PiD | BCPR | MORD | MORD − PiD | MORD − BCPR |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for seed, report in zip(args.seeds, reports):
            summary = report[dataset]["summary"]
            vals = [100 * summary[key]["mAcc"] for key in
                    ("PiD", "BCPR", "MORD", "MORD-PiD", "MORD-BCPR")]
            lines.append(f"| {seed} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
        lines.append("")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
