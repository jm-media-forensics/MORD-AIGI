# -*- coding: utf-8 -*-
"""Recompute the manuscript tables from the per-image predictions in reproduce/predictions.

Needs only NumPy and scikit-learn (no images, no checkpoints, no GPU):

    python reproduce/recompute.py

Each line prints the recomputed value and the value printed in the manuscript; a
line is marked FAIL if the two differ at the manuscript's precision. Conventions
are those of the evaluation code: a branch predicts "generated" when its logit is
> 0; MORD (probability averaging) predicts "generated" when the two branch logits
sum to > 0, which is the same decision as averaged probabilities > 0.5 but avoids
float rounding; AP is computed on float64 sigmoid probabilities (MORD: their
mean); mAcc/mAP are unweighted means over generators.
"""
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictions")
CONDS = ["jpeg_95", "jpeg_85", "jpeg_75", "blur_0.5", "blur_1.0", "blur_2.0",
         "noise_0.01", "noise_0.02", "noise_0.05", "resize_0.5", "resize_0.7"]
NOISE = ["noise_0.01", "noise_0.02", "noise_0.05"]
FAILS = []


def load(rel):
    return np.load(os.path.join(P, rel), allow_pickle=False)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def check(label, got, expected, digits):
    ok = round(float(got), digits) == round(float(expected), digits) or abs(got - expected) < 0.5 * 10 ** -digits + 1e-9
    if not ok:
        FAILS.append(label)
    print(f"  {'ok  ' if ok else 'FAIL'} {label:58s} {got:8.{digits}f}   manuscript {expected:.{digits}f}")


# ---------------- clean benchmarks: files with <generator>__lb (BCPR), __lp (PiD), __y ----------------
def clean_metrics(rel):
    d = load(rel)
    gens = [k[:-3] for k in d.files if k.endswith("__y")]
    acc = {"BCPR": [], "PiD": [], "MORD": []}
    ap = {"BCPR": [], "PiD": [], "MORD": []}
    for g in gens:
        y, b, p = d[g + "__y"], d[g + "__lb"], d[g + "__lp"]
        for name, pred, prob in (("BCPR", b > 0, sig(b)), ("PiD", p > 0, sig(p)),
                                 ("MORD", b + p > 0, 0.5 * sig(b) + 0.5 * sig(p))):
            acc[name].append(100 * np.mean(pred.astype(int) == y))
            ap[name].append(100 * average_precision_score(y, prob))
    return {k: np.mean(v) for k, v in acc.items()}, {k: np.mean(v) for k, v in ap.items()}


def mean_over(files):
    rs = [clean_metrics(f) for f in files]
    return ({k: np.mean([r[0][k] for r in rs]) for k in rs[0][0]},
            {k: np.mean([r[1][k] for r in rs]) for k in rs[0][1]})


print("Tables 3, 4, 7(a): UniversalFakeDetect, seed-100 models")
acc, ap = clean_metrics("clean_seed100/last_epoch_ufd.npz")
for k, a, m in (("PiD", 95.51, 99.27), ("BCPR", 96.02, 99.35), ("MORD", 97.09, 99.67)):
    check(f"UFD {k} mAcc", acc[k], a, 2); check(f"UFD {k} mAP", ap[k], m, 2)
print("Tables 5, 7(a): Self-Synthesis, seed-100 models")
acc, ap = clean_metrics("clean_seed100/last_epoch_selfsyn.npz")
for k, a, m in (("PiD", 97.51, 99.32), ("BCPR", 97.42, 99.63), ("MORD", 98.27, 99.75)):
    check(f"Self-Synthesis {k} mAcc", acc[k], a, 2); check(f"Self-Synthesis {k} mAP", ap[k], m, 2)
print("Tables 6, 7(a): GenImage, seed-100 models")
acc, ap = clean_metrics("clean_seed100/table4_genimage.npz")
for k, a, m in (("PiD", 99.72, 100.00), ("BCPR", 97.46, 99.82), ("MORD", 99.88, 99.99)):
    check(f"GenImage {k} mAcc", acc[k], a, 2); check(f"GenImage {k} mAP", ap[k], m, 2)
print("Table 7(b): seeds 1-3 (mean)")
for name, fmt, exp in (("UFD", "clean_seeds123/independent_s{}_ufd.npz", (95.49, 95.94, 96.52)),
                       ("Self-Synthesis", "clean_seeds123/independent_s{}_selfsyn.npz", (98.07, 97.64, 98.38)),
                       ("GenImage", "clean_seeds123/independent_s{}_genimage.npz", (99.73, 96.79, 99.89))):
    acc, _ = mean_over([fmt.format(s) for s in (1, 2, 3)])
    for k, e in zip(("PiD", "BCPR", "MORD"), exp):
        check(f"{name} {k} mAcc, mean of seeds 1-3", acc[k], e, 2)
print("Table 10: WildRF, seeds 1-3 (mean over platforms, then seeds)")
acc, ap = mean_over([f"wildrf_seeds123/wildrf_resize_lr4e4_s{s}_wildrf.npz" for s in (1, 2, 3)])
for k, a, m in (("PiD", 72.6, 86.2), ("BCPR", 76.7, 91.0), ("MORD", 77.1, 91.5)):
    check(f"WildRF {k} mean Acc", acc[k], a, 1); check(f"WildRF {k} mean AP", ap[k], m, 1)
print("Tables 16-19: BCPR ablations on UniversalFakeDetect (BCPR branch)")
for f, a, m, label in (
        ("ablation_ufd/noVrounding_ufd.npz", 95.77, 99.27, "no basis quantization (q_v none)"),
        ("ablation_ufd/progan_bcpr_noquantcoef_ufd.npz", 86.22, 93.22, "no coefficient quantization"),
        ("ablation_ufd/progan_bcpr_norescale_ufd.npz", 88.51, 94.56, "no re-scaling"),
        ("ablation_ufd/lab_resume_k2_ufd.npz", 95.36, 98.75, "k = 2"),
        ("ablation_ufd/ablationk=8_ufd.npz", 94.62, 99.18, "k = 8"),
        ("ablation_ufd/lab_resume_k16_ufd.npz", 91.71, 97.46, "k = 16"),
        ("ablation_ufd/kequals32_ufd.npz", 90.26, 96.76, "k = 32"),
        ("ablation_ufd/0.006_ufd.npz", 91.77, 97.52, "q = 0.006"),
        ("ablation_ufd/qtimes2_ufd.npz", 93.13, 98.83, "q = 0.012"),
        ("ablation_ufd/qtimes3_ufd.npz", 95.68, 99.15, "q = 0.018"),
        ("ablation_ufd/0.006times5_ufd.npz", 96.11, 99.32, "q = 0.03"),
        ("ablation_ufd/progan_bcpr_qv0005_ufd.npz", 95.43, 99.30, "q_v = 0.005"),
        ("ablation_ufd/progan_bcpr_qv002_ufd.npz", 95.79, 99.26, "q_v = 0.02"),
        ("ablation_ufd/progan_bcpr_qv005_ufd.npz", 95.91, 99.02, "q_v = 0.05")):
    acc, ap = clean_metrics(f)
    check(f"{label} mAcc", acc["BCPR"], a, 2); check(f"{label} mAP", ap["BCPR"], m, 2)


# ---------------- perturbation pools: labels, gens, logits_<condition> ----------------
def logit(d, c, col=0):
    a = d["logits_" + c]
    return a[:, col] if a.ndim == 2 else a


def macc(y, g, pred):
    return np.mean([100 * np.mean(pred[g == k] == y[g == k]) for k in np.unique(g)])


def single(rel, conds, col=0):
    d = load(rel)
    return {c: macc(d["labels"], d["gens"], (logit(d, c, col) > 0).astype(int)) for c in conds}


def fused(rel_a, rel_b, conds, cols=(0, 0)):
    a = load(rel_a); b = a if rel_b is None else load(rel_b)
    if rel_b is not None:
        assert np.array_equal(a["paths"], b["paths"]), (rel_a, rel_b)
    return {c: macc(a["labels"], a["gens"], ((logit(a, c, cols[0]) + logit(b, c, cols[1])) > 0).astype(int))
            for c in conds}


def mean11(r):
    return np.mean([r[c] for c in CONDS])


print("Table 8: original encoding, mild augmentation, seed-100 two-branch model")
print("  (noise rows are excluded: the archived predictions come from a re-evaluation in which the")
print("   Gaussian noise was redrawn; the printed noise rows differ from them by up to 0.4 points)")
J = "table5_pool_cap800/mord_s1.npz"
b, p, m = single(J, CONDS, 0), single(J, CONDS, 1), fused(J, None, CONDS, (0, 1))
for c, eb, ep, em in (("jpeg_75", 65.8, 88.3, 86.4), ("jpeg_85", 70.7, 88.4, 86.6), ("jpeg_95", 70.8, 82.8, 82.0),
                      ("blur_0.5", 85.9, 87.5, 89.0), ("blur_1.0", 85.8, 86.3, 89.3), ("blur_2.0", 72.5, 66.4, 69.1),
                      ("resize_0.5", 87.0, 85.4, 89.4), ("resize_0.7", 85.3, 89.1, 91.0)):
    check(f"{c} BCPR mAcc", b[c], eb, 1); check(f"{c} PiD mAcc", p[c], ep, 1); check(f"{c} MORD mAcc", m[c], em, 1)
print("Table 9: cross-generator mAcc averaged over the 11 conditions (same perturbed images)")
print("  (these means include the three noise conditions, so they are compared within 0.4 points)")
for label, got, e in (("NPR", mean11(single("table5_pool_cap800/npr.npz", CONDS)), 72.4),
                      ("UnivFD (early-stopped checkpoint)", mean11(single("table5_pool_cap800/univfd_best.npz", CONDS)), 71.6),
                      ("MORD", mean11(m), 77.5)):
    ok = abs(got - e) <= 0.4
    FAILS.extend([] if ok else [label])
    print(f"  {'ok  ' if ok else 'FAIL'} {label:58s} {got:8.2f}   manuscript {e:.1f}  (noise redrawn)")

FM = "encctrl_v1_aggr/"
FMB = [FM + "bcpr_encv1agg.npz", FM + "bcpr_encv1agg_s2.npz", FM + "bcpr_encv1agg_s3.npz"]
FMP = [FM + "pid_encv1agg.npz", FM + "pid_encv1agg_s2.npz", FM + "pid_encv1agg_s3.npz"]
FMN = [FM + "npr_encv1agg.npz", FM + "npr_encv1agg_s2.npz", FM + "npr_encv1agg_s3.npz"]
ALL = ["clean"] + CONDS


def seeds_single(files):
    rs = [single(f, ALL) for f in files]
    return np.mean([r["clean"] for r in rs]), np.mean([mean11(r) for r in rs])


def seeds_pair(pairs):
    rs = [fused(a, b, ALL) for a, b in pairs]
    return np.mean([r["clean"] for r in rs]), np.mean([mean11(r) for r in rs])


print("Table 11 (upper block): format-matched control, seeds 1-3, Clean / Mean of 11")
for name, files, ec, em in (("PiD branch", FMP, 84.2, 71.5), ("BCPR branch", FMB, 78.8, 70.5), ("NPR", FMN, 73.7, 70.8),
                            ("FreqNet", [FM + f"freqnet_encv1agg_s{s}.npz" for s in (1, 2, 3)], 79.8, 69.8),
                            ("UnivFD", [FM + f"univfd_encv1agg_s{s}.npz" for s in (1, 2, 3)], 78.7, 73.8)):
    c, mm = seeds_single(files); check(f"FM {name} Clean", c, ec, 1); check(f"FM {name} Mean", mm, em, 1)
c, mm = seeds_pair(list(zip(FMB, FMP))); check("FM MORD Clean", c, 87.3, 1); check("FM MORD Mean", mm, 74.2, 1)

S = "r2_symmetric_baselines/r2_symtab_{}_s{}.npz"
print("Table 11 (lower block): symmetric control, seeds 1-3, Clean / Mean of 11")
for name, key, ec, em in (("PiD branch", "pid", 70.2, 58.5), ("BCPR branch", "bcpr", 70.2, 62.1), ("NPR", "npr", 70.0, 67.7),
                          ("FreqNet", "freqnet", 65.9, 60.3), ("UnivFD", "univfd", 74.2, 72.1)):
    c, mm = seeds_single([S.format(key, s) for s in (1, 2, 3)]); check(f"SYM {name} Clean", c, ec, 1); check(f"SYM {name} Mean", mm, em, 1)
c, mm = seeds_pair([(S.format("bcpr", s), S.format("pid", s)) for s in (1, 2, 3)])
check("SYM MORD Clean", c, 72.7, 1); check("SYM MORD Mean", mm, 63.0, 1)

print("Table 12: fusion of detector pairs in the format-matched control (mean over three pairs)")
three = lambda f: [(f[0], f[1]), (f[1], f[2]), (f[0], f[2])]
for name, pairs, ec, em in (("PiD + PiD", three(FMP), 85.4, 72.2), ("BCPR + BCPR", three(FMB), 80.6, 71.7),
                            ("NPR + NPR", three(FMN), 74.0, 71.3), ("BCPR + NPR", list(zip(FMB, FMN)), 77.9, 73.6),
                            ("PiD + NPR", list(zip(FMP, FMN)), 80.4, 74.4), ("BCPR + PiD (MORD)", list(zip(FMB, FMP)), 87.3, 74.2)):
    c, mm = seeds_pair(pairs); check(f"{name} Clean", c, ec, 1); check(f"{name} Mean", mm, em, 1)

print("Table 13: composed perturbations, format-matched control, seeds 1-3")
CH = ["resize_0.5+jpeg_75", "blur_1.0+jpeg_75", "resize_0.7+jpeg_85", "blur_0.5+resize_0.7+jpeg_85",
      "resize_0.7+jpeg_95", "blur_0.5+resize_0.7", "resize_0.5+blur_1.0"]
C3 = "composed_v1_aggr3/{}_s{}.npz"
exp13 = {"bcpr": (76.6, 76.3, 80.5, 79.8, 75.3, 74.0, 75.4), "pid": (89.0, 89.2, 85.4, 85.3, 79.4, 74.2, 72.7),
         "npr": (71.2, 71.2, 68.9, 69.8, 68.9, 70.0, 70.7), "freqnet": (82.7, 85.4, 82.6, 83.0, 67.3, 64.5, 62.1),
         "univfd": (72.1, 70.8, 75.2, 74.5, 76.2, 75.4, 72.0)}
for key, exp in exp13.items():
    rs = [single(C3.format(key, s), CH) for s in (1, 2, 3)]
    for c, e in zip(CH, exp):
        check(f"{key} {c}", np.mean([r[c] for r in rs]), e, 1)
rs = [fused(C3.format("bcpr", s), C3.format("pid", s), CH) for s in (1, 2, 3)]
for c, e in zip(CH, (85.3, 85.3, 86.0, 85.8, 81.5, 76.9, 78.3)):
    check(f"MORD {c}", np.mean([r[c] for r in rs]), e, 1)

print("Table 20: BCPR variants in the format-matched control")


def variant_stats(fb, fp):
    b = single(fb, ALL); m = fused(fb, fp, ALL)
    return np.array([b["clean"], np.mean([b[c] for c in NOISE]), mean11(b), m["clean"], mean11(m)])


default = [variant_stats(FMB[i], FMP[i]) for i in range(3)]
for i, (name, e) in enumerate(zip(("BCPR Clean", "BCPR Noise", "BCPR Mean", "MORD Clean", "MORD Mean"),
                                  (78.8, 58.1, 70.5, 87.3, 74.2))):
    check(f"default {name} (mean of seeds 1-3)", np.mean([d[i] for d in default]), e, 1)
for v, label, e in (("qv0005", "q_v = 0.005 (seed 1)", (82.0, 59.2, 72.5, 88.9, 74.4)),
                    ("qv002", "q_v = 0.02 (seed 1)", (76.9, 64.7, 71.1, 87.0, 75.2)),
                    ("sp_fine3", "sigma' = [0.2, 0.05, 0.1] (seed 1)", (76.0, 60.7, 70.6, 86.7, 74.8))):
    r = variant_stats(FM + f"bcprv_{v}.npz", FMP[0])
    for i, name in enumerate(("BCPR Clean", "BCPR Noise", "BCPR Mean", "MORD Clean", "MORD Mean")):
        check(f"{label} {name}", r[i], e[i], 1)
for v, label, e in (("qv005", "q_v = 0.05", (-2.3, 8.7, 1.2, -2.3, 0.7)),
                    ("noqv", "no basis quantization", (1.8, -1.5, 1.1, 0.2, -0.4)),
                    ("sp_equal", "sigma' = [0.2, 0.05, 0.025]", (0.5, -3.6, -0.7, 0.1, -0.5)),
                    ("pca_image", "image-level PCA basis", (-4.6, -3.1, -1.7, -1.8, -1.2)),
                    ("pca_fixed", "fixed global color basis", (-5.1, 1.9, 0.8, -3.1, 0.4))):
    fs = [FM + f"bcprv_{v}.npz", f"r2_variants_s2/bcprv_{v}_s2.npz", f"r2_variants_s3/bcprv_{v}_s3.npz"]
    diff = np.mean([variant_stats(fs[i], FMP[i]) - default[i] for i in range(3)], axis=0)
    for i, name in enumerate(("BCPR Clean", "BCPR Noise", "BCPR Mean", "MORD Clean", "MORD Mean")):
        check(f"Delta {label} {name}", diff[i], e[i], 1)

print()
print("all values match" if not FAILS else f"{len(FAILS)} mismatches: {FAILS}")
sys.exit(1 if FAILS else 0)
