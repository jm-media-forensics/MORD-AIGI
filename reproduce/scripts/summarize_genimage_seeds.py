"""Summarize clean GenImage main-table evaluations across independent seeds 1-3."""
import argparse
import json
import os
import statistics


METHODS = ("BCPR", "PiD", "MORD", "MORD-BCPR", "MORD-PiD")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    reports = []
    for seed in (1, 2, 3):
        path = os.path.join(args.dir, f"independent_s{seed}.json")
        with open(path, encoding="utf-8") as f:
            reports.append(json.load(f)["genimage"]["summary"])

    lines = ["# Clean GenImage: independent BCPR/PiD, seeds 1–3", "",
             "Each cell is mean ± sample SD across training seeds in percent.",
             "Per-seed image bootstrap confidence intervals are in the individual reports.", "",
             "| Method | mAcc (%) | mAP (%) |", "|---|---:|---:|"]
    for method in METHODS:
        cells = []
        for metric in ("mAcc", "mAP"):
            values = [100 * r[method][metric] for r in reports]
            cells.append(f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}")
        lines.append(f"| {method} | {cells[0]} | {cells[1]} |")
    lines += ["", "| Seed | BCPR mAcc | PiD mAcc | MORD mAcc | MORD − BCPR | MORD − PiD |",
              "|---:|---:|---:|---:|---:|---:|"]
    for seed, report in zip((1, 2, 3), reports):
        vals = [100 * report[m]["mAcc"] for m in METHODS]
        lines.append(f"| {seed} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
