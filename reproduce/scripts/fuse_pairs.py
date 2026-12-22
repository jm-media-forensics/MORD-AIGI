# -*- coding: utf-8 -*-
"""
Decision-level fusion of any two detectors / branches from dump_logits.py output
(checklist 0.5), with the metrics needed for R2-1, R1-3 and R1-9.

Branch names: a MORD file <tag>.npz gives <tag>.bcpr and <tag>.pid; an NPR / UnivFD
file <tag>.npz gives <tag>. Fusion is probability averaging (paper Eq. 18):
p = (sigmoid(a) + sigmoid(b)) / 2, decision p > 0.5, which equals a + b > 0.

Per condition and pair it reports, on the pooled set (Table 5 protocol):
  Acc and AP of each single branch and of the fusion,
  gain = Acc(fusion) - max(Acc(a), Acc(b)) per condition (stricter: best branch chosen per
  condition); the summary also gives the paper-style gain over the branch with the
  higher 11-condition mean,
  error-set Jaccard and oracle Acc (correct if either branch is correct), at logit > 0.
Summary = mean over the 11 perturbed conditions (clean reported separately), with
paired, generator-and-class-stratified bootstrap 95% CIs (same resampled images for
every condition, branch and pair).

  python fuse_pairs.py --npz logits/table5_pool/mord_s1.npz logits/table5_pool/npr.npz \
      --pair mord_s1.bcpr+mord_s1.pid --pair mord_s1.pid+npr --pair mord_s1.bcpr+npr \
      --out results/pairs_table5
"""
import argparse
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def load_branches(files):
    br, ref = {}, None
    for f in files:
        d = np.load(f, allow_pickle=False)
        tag = os.path.splitext(os.path.basename(f))[0]
        if ref is None:
            ref = {k: d[k] for k in ("labels", "gens", "gen_names", "paths", "conditions")}
        else:
            assert np.array_equal(ref["paths"], d["paths"]), f"{f}: different sample list"
        conds = [str(c) for c in d["conditions"]]
        cols = ["bcpr", "pid"] if str(d["kind"]) == "mord" else [None]
        for j, col in enumerate(cols):
            name = f"{tag}.{col}" if col else tag
            br[name] = {c: d[f"logits_{c}"][:, j] for c in conds}
    return br, ref


def stratified_indices(labels, gens, B, rng):
    strata = [np.where((labels == l) & (gens == g))[0]
              for g in np.unique(gens) for l in (0, 1)]
    strata = [s for s in strata if len(s)]
    return np.concatenate([s[rng.integers(0, len(s), size=(B, len(s)))] for s in strata], axis=1)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--npz", nargs="+", required=True)
    pa.add_argument("--pair", action="append", required=True, help="branchA+branchB")
    pa.add_argument("--bootstrap", type=int, default=1000)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--out", default="results/pairs")
    a = pa.parse_args()

    br, ref = load_branches(a.npz)
    y, gens = ref["labels"], ref["gens"]
    conds = [str(c) for c in ref["conditions"]]
    perturbed = [c for c in conds if c != "clean"]
    print("branches:", sorted(br))
    idx = stratified_indices(y, gens, a.bootstrap, np.random.default_rng(a.seed))

    def correct(scores_logit):
        return (scores_logit > 0).astype(int) == y

    report = {"n": int(len(y)), "generators": [str(g) for g in ref["gen_names"]],
              "conditions": conds, "bootstrap": a.bootstrap, "pairs": {}}
    md = [f"# Pairwise fusion on the Table 5 pool (n = {len(y)}, probability averaging)", ""]

    for pair in a.pair:
        A, Bn = pair.split("+")
        rows, boot = {}, {k: np.zeros(a.bootstrap) for k in ("acc_a", "acc_b", "acc_f", "gain", "oracle")}
        for c in conds:
            la, lb = br[A][c], br[Bn][c]
            ca, cb, cf = correct(la), correct(lb), correct(la + lb)
            pf = 0.5 * sigmoid(la) + 0.5 * sigmoid(lb)
            wa, wb = ~ca, ~cb
            union = (wa | wb).sum()
            r = {"acc_a": ca.mean(), "acc_b": cb.mean(), "acc_f": cf.mean(),
                 "ap_a": average_precision_score(y, sigmoid(la)),
                 "ap_b": average_precision_score(y, sigmoid(lb)),
                 "ap_f": average_precision_score(y, pf),
                 "jaccard": float((wa & wb).sum() / union) if union else 0.0,
                 "oracle": (ca | cb).mean()}
            r["gain"] = r["acc_f"] - max(r["acc_a"], r["acc_b"])
            rows[c] = {k: float(v) for k, v in r.items()}
            if c in perturbed:  # accumulate bootstrap means over the 11 perturbed conditions
                ba, bb, bf = ca[idx].mean(1), cb[idx].mean(1), cf[idx].mean(1)
                boot["acc_a"] += ba / len(perturbed)
                boot["acc_b"] += bb / len(perturbed)
                boot["acc_f"] += bf / len(perturbed)
                boot["gain"] += (bf - np.maximum(ba, bb)) / len(perturbed)
                boot["oracle"] += (ca | cb)[idx].mean(1) / len(perturbed)
        mean = {k: float(np.mean([rows[c][k] for c in perturbed])) for k in rows[conds[0]]}
        # Paper-style gain: fused mean minus the better branch's mean over the 11 conditions
        # (MORD 77.5 vs PiD 76.5). `gain` above is stricter: the better branch is picked per condition.
        mean["gain_vs_better_branch"] = mean["acc_f"] - max(mean["acc_a"], mean["acc_b"])
        boot["gain_vs_better_branch"] = boot["acc_f"] - np.maximum(boot["acc_a"], boot["acc_b"])
        summary = {k: {"mean": mean[k], "ci95": ci(boot[k])} if k in boot else {"mean": mean[k]}
                   for k in mean}
        report["pairs"][pair] = {"per_condition": rows, "mean_11_perturbations": summary}

        md += [f"## {A} + {Bn}", "",
               "| Condition | Acc A | Acc B | Acc fused | Gain | AP A | AP B | AP fused | Jaccard | Oracle |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in conds:
            r = rows[c]
            md.append(f"| {c} | {r['acc_a']*100:.1f} | {r['acc_b']*100:.1f} | {r['acc_f']*100:.1f} | "
                      f"{r['gain']*100:+.1f} | {r['ap_a']*100:.1f} | {r['ap_b']*100:.1f} | {r['ap_f']*100:.1f} | "
                      f"{r['jaccard']:.3f} | {r['oracle']*100:.1f} |")
        s = summary
        fmt = lambda k, sign="": (f"{s[k]['mean']*100:{sign}.2f} [{s[k]['ci95'][0]*100:{sign}.2f}, "
                                  f"{s[k]['ci95'][1]*100:{sign}.2f}]")
        md += ["", f"Mean over the 11 perturbations (95% bootstrap CI): Acc A {fmt('acc_a')}, "
                   f"Acc B {fmt('acc_b')}, Acc fused {fmt('acc_f')}, "
                   f"**gain vs better branch {fmt('gain_vs_better_branch', '+')}**, "
                   f"gain vs per-condition best {fmt('gain', '+')}, "
                   f"oracle {fmt('oracle')}; mean AP fused {s['ap_f']['mean']*100:.2f}; "
                   f"mean Jaccard {s['jaccard']['mean']:.3f}", ""]
        print(f"{pair:28s} mean11: A {s['acc_a']['mean']*100:.2f}  B {s['acc_b']['mean']*100:.2f}  "
              f"fused {s['acc_f']['mean']*100:.2f}  vs-better {fmt('gain_vs_better_branch', '+')}  "
              f"vs-per-cond-best {fmt('gain', '+')}  oracle {s['oracle']['mean']*100:.2f}  "
              f"Jaccard {s['jaccard']['mean']:.3f}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(report, f, indent=2)
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {a.out}.md / .json")


if __name__ == "__main__":
    main()
