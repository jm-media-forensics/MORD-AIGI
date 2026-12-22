"""Three-seed calibration, weighted fusion, and low-FPR operational metrics.

All temperatures, fusion weights and low-FPR thresholds are fixed using the
format-matched SDv1.4 validation split. Test images are used only for reporting.
Precision under assumed prevalence uses Bayes' formula and is not an observed
prevalence in the balanced GenImage benchmark.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from paired_comparisons import load


def ece(probability, labels, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    # Match the first-round paper's confidence-based ECE definition exactly.
    confidence = np.where(probability >= 0.5, probability, 1 - probability)
    prediction = (probability >= 0.5).astype(int)
    result = 0.0
    for index in range(bins):
        lo, hi = edges[index], edges[index + 1]
        mask = ((confidence > lo) & (confidence <= hi) if lo > 0
                else (confidence >= lo) & (confidence <= hi))
        if mask.any():
            result += mask.mean() * abs(np.mean(prediction[mask] == labels[mask]) - confidence[mask].mean())
    return float(result)


def metrics(probability, labels):
    p = np.clip(probability, 1e-7, 1 - 1e-7)
    return {"ece": ece(p, labels), "brier": float(np.mean((p - labels) ** 2)),
            "nll": float(-np.mean(labels * np.log(p) + (1 - labels) * np.log1p(-p))),
            "accuracy": float(np.mean((p > 0.5) == labels))}


def fit_temperature(logits, labels):
    def objective(log_t):
        return metrics(expit(logits / np.exp(log_t)), labels)["nll"]
    result = minimize_scalar(objective, bounds=(-3, 3), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization failed")
    return float(np.exp(result.x))


def threshold_from_validation(probability, labels, target_fpr):
    reals = np.sort(probability[labels == 0])
    allowed = int(np.floor(target_fpr * len(reals)))
    return float(reals[-allowed - 1] if allowed < len(reals) else 0.0)


def rates_and_precision(probability, labels, threshold):
    positives = probability > threshold
    fpr = float(positives[labels == 0].mean())
    tpr = float(positives[labels == 1].mean())
    precision = {}
    for prevalence in (0.01, 0.1, 0.5):
        denominator = prevalence * tpr + (1 - prevalence) * fpr
        precision[str(prevalence)] = float(prevalence * tpr / denominator) if denominator else None
    return {"fpr": fpr, "tpr": tpr, "precision_by_assumed_prevalence": precision}


def prediction_pair(folder, first_name, second_name):
    first = load(Path(folder) / first_name)
    second = load(Path(folder) / second_name, first["paths"])
    if not np.array_equal(first["labels"], second["labels"]):
        raise ValueError("Labels differ")
    return first, second


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/r2_20261215/posthoc_metrics")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    seeds = args.seeds
    output = {"validation_rule": "SDv1.4 clean validation; no test-set tuning",
              "seeds": {}, "summary": {}}
    for seed in seeds:
        if seed == 1 and not Path("logits/r2_v1_val_s123/r2_val_bcpr_s1.npz").exists():
            validation_b, validation_p = prediction_pair(
                "logits/v1_val", "bcpr_encv1agg.npz", "pid_encv1agg.npz")
        else:
            validation_b, validation_p = prediction_pair(
                "logits/r2_v1_val_s123", f"r2_val_bcpr_s{seed}.npz", f"r2_val_pid_s{seed}.npz")
        vlabels = validation_b["labels"]
        vb = validation_b["logits_clean"][:, 0]
        vp = validation_p["logits_clean"][:, 0]
        tb = fit_temperature(vb, vlabels)
        tp = fit_temperature(vp, vlabels)
        grid = np.linspace(0, 1, 21)
        v_accuracy = np.array([metrics(w * expit(vb) + (1 - w) * expit(vp), vlabels)["accuracy"]
                               for w in grid])
        best = np.flatnonzero(v_accuracy == v_accuracy.max())
        weight = float(grid[min(best, key=lambda index: abs(grid[index] - 0.5))])
        thresholds = {str(rate): threshold_from_validation(
            0.5 * expit(vb) + 0.5 * expit(vp), vlabels, rate) for rate in (0.01, 0.05)}

        suffix = "" if seed == 1 else f"_s{seed}"
        test_b, test_p = prediction_pair("logits/encctrl_v1_aggr",
                                         f"bcpr_encv1agg{suffix}.npz", f"pid_encv1agg{suffix}.npz")
        labels, generators = test_b["labels"], test_b["gens"]
        conditions = [str(x) for x in test_b["conditions"]]
        result = {"temperature_bcpr": tb, "temperature_pid": tp,
                  "validation_weight_bcpr": weight, "validation_accuracy": float(v_accuracy.max()),
                  "thresholds": thresholds, "conditions": {}, "generators_clean": {}, "composed": {}}
        for condition in conditions:
            b = test_b[f"logits_{condition}"][:, 0]
            p = test_p[f"logits_{condition}"][:, 0]
            raw = 0.5 * expit(b) + 0.5 * expit(p)
            calibrated = 0.5 * expit(b / tb) + 0.5 * expit(p / tp)
            weighted = weight * expit(b) + (1 - weight) * expit(p)
            item = {"raw": metrics(raw, labels), "temperature_scaled": metrics(calibrated, labels),
                    "weighted_accuracy": metrics(weighted, labels)["accuracy"],
                    "pid_accuracy": metrics(expit(p), labels)["accuracy"]}
            item["operating_points"] = {rate: rates_and_precision(raw, labels, threshold)
                                        for rate, threshold in thresholds.items()}
            result["conditions"][condition] = item
            if condition == "clean":
                for index, name in enumerate(test_b["gen_names"]):
                    mask = generators == index
                    result["generators_clean"][str(name)] = {
                        "raw": metrics(raw[mask], labels[mask]),
                        "temperature_scaled": metrics(calibrated[mask], labels[mask])}

        composed_b, composed_p = prediction_pair("logits/composed_v1_aggr3",
                                                 f"bcpr_s{seed}.npz", f"pid_s{seed}.npz")
        for condition in composed_b["conditions"]:
            name = str(condition)
            b = composed_b[f"logits_{name}"][:, 0]
            p = composed_p[f"logits_{name}"][:, 0]
            result["composed"][name] = {
                "equal_accuracy": metrics(0.5 * expit(b) + 0.5 * expit(p), composed_b["labels"])["accuracy"],
                "weighted_accuracy": metrics(weight * expit(b) + (1 - weight) * expit(p), composed_b["labels"])["accuracy"],
                "pid_accuracy": metrics(expit(p), composed_b["labels"])["accuracy"]}
        output["seeds"][str(seed)] = result

    rows = []
    for condition in conditions:
        observations = [output["seeds"][str(seed)]["conditions"][condition] for seed in seeds]
        row = {"condition": condition}
        for key in ("ece", "brier", "nll", "accuracy"):
            for variant in ("raw", "temperature_scaled"):
                values = np.array([x[variant][key] for x in observations])
                row[f"{variant}_{key}_mean"] = float(values.mean())
                row[f"{variant}_{key}_seed_sd"] = float(values.std(ddof=1)) if len(values) > 1 else None
        output["summary"][condition] = row
        rows.append(row)

    md = ["# Three-seed posthoc analysis", "",
          "Temperatures, fusion weights, and operating thresholds use clean validation only.", "",
          "| Seed | T BCPR | T PiD | BCPR weight | Validation accuracy (%) |",
          "|---:|---:|---:|---:|---:|"]
    for seed in seeds:
        result = output["seeds"][str(seed)]
        md.append(f"| {seed} | {result['temperature_bcpr']:.3f} | {result['temperature_pid']:.3f} | "
                  f"{result['validation_weight_bcpr']:.2f} | {result['validation_accuracy']*100:.2f} |")
    md += ["", "| Condition | Raw ECE mean±seed SD | TS ECE mean±seed SD | Raw accuracy mean (%) | Weighted accuracy mean (%) | PiD accuracy mean (%) |",
           "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        condition = row["condition"]
        observations = [output["seeds"][str(seed)]["conditions"][condition] for seed in seeds]
        weighted = np.mean([x["weighted_accuracy"] for x in observations]) * 100
        pid = np.mean([x["pid_accuracy"] for x in observations]) * 100
        raw_sd = f"{row['raw_ece_seed_sd']:.3f}" if row["raw_ece_seed_sd"] is not None else "n/a"
        ts_sd = f"{row['temperature_scaled_ece_seed_sd']:.3f}" if row["temperature_scaled_ece_seed_sd"] is not None else "n/a"
        md.append(f"| {condition} | {row['raw_ece_mean']:.3f}±{raw_sd} | "
                  f"{row['temperature_scaled_ece_mean']:.3f}±{ts_sd} | "
                  f"{row['raw_accuracy_mean']*100:.2f} | {weighted:.2f} | {pid:.2f} |")
    md += ["", "## Low-FPR operating points", "",
           "Thresholds are chosen separately for each seed using only validation real images; reported FPR/TPR are on test images.", "",
           "| Target validation FPR | Test condition | Measured test FPR mean (%) | Test TPR mean (%) | Precision at 1% prevalence mean (%) | Precision at 10% prevalence mean (%) |",
           "|---:|---|---:|---:|---:|---:|"]
    for rate in ("0.01", "0.05"):
        for condition in ("clean", "noise_0.02", "jpeg_75"):
            observations = [output["seeds"][str(seed)]["conditions"][condition]["operating_points"][rate]
                            for seed in seeds]
            precision_1 = [x["precision_by_assumed_prevalence"]["0.01"] for x in observations]
            precision_10 = [x["precision_by_assumed_prevalence"]["0.1"] for x in observations]
            means = {"fpr": np.mean([x["fpr"] for x in observations]) * 100,
                     "tpr": np.mean([x["tpr"] for x in observations]) * 100,
                     "p1": np.mean([x for x in precision_1 if x is not None]) * 100 if any(x is not None for x in precision_1) else None,
                     "p10": np.mean([x for x in precision_10 if x is not None]) * 100 if any(x is not None for x in precision_10) else None}
            p1 = f"{means['p1']:.2f}" if means["p1"] is not None else "undefined"
            p10 = f"{means['p10']:.2f}" if means["p10"] is not None else "undefined"
            md.append(f"| {float(rate)*100:.0f}% | {condition} | {means['fpr']:.2f} | {means['tpr']:.2f} | "
                      f"{p1} | {p10} |")
    md += ["", "Precision values transport measured TPR/FPR to an assumed class prevalence; they are not directly observed in the balanced test set."]
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix(".json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    destination.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
