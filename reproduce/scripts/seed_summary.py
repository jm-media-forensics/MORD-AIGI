# -*- coding: utf-8 -*-
"""
Mean +- std over seeds of BCPR, PiD, MORD (BCPR+PiD probability averaging) and a
baseline, on clean images and averaged over the 11 perturbations, plus per-generator
clean accuracy. Reads dump_logits.py outputs from one directory.

  python seed_summary.py --dir logits/encctrl_v1 \
      --run s1:bcpr_encv1:pid_encv1:npr_encv1 --run s2:bcpr_encv1_s2:pid_encv1_s2:npr_encv1_s2 \
      --out results/seeds_v1.md
"""
import argparse
import os

import numpy as np

PERT = ["jpeg_95", "jpeg_85", "jpeg_75", "blur_0.5", "blur_1.0", "blur_2.0",
        "noise_0.01", "noise_0.02", "noise_0.05", "resize_0.5", "resize_0.7"]


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--dir", required=True)
    pa.add_argument("--run", action="append", required=True, help="name:bcpr_tag:pid_tag:baseline_tag")
    pa.add_argument("--out", default=None)
    a = pa.parse_args()

    def L(tag):
        return np.load(os.path.join(a.dir, f"{tag}.npz"))

    rows, gen_rows, names = [], [], None
    for spec in a.run:
        name, tb, tp, tn = spec.split(":")
        b, p, n = L(tb), L(tp), L(tn)
        y, g = b["labels"], b["gens"]
        names = [str(x) for x in b["gen_names"]]

        def acc(cond):
            lb, lp, ln = b[f"logits_{cond}"][:, 0], p[f"logits_{cond}"][:, 0], n[f"logits_{cond}"][:, 0]
            preds = {"BCPR": lb > 0, "PiD": lp > 0, "MORD": lb + lp > 0, "base": ln > 0}
            return {k: np.mean(v.astype(int) == y) * 100 for k, v in preds.items()}, preds

        clean, cp = acc("clean")
        m11 = {k: np.mean([acc(c)[0][k] for c in PERT]) for k in clean}
        rows.append((name, clean, m11))
        gen_rows.append({k: [np.mean(cp[k][g == i].astype(int) == y[g == i]) * 100 for i in range(len(names))]
                         for k in ("MORD", "PiD", "base")})

    keys = ["BCPR", "PiD", "MORD", "base"]
    out = ["| run | " + " | ".join(f"{k} clean" for k in keys) + " | " + " | ".join(f"{k} mean11" for k in keys)
           + " | MORD-PiD clean | MORD-base clean | MORD-PiD mean11 | MORD-base mean11 |",
           "|---" * (2 * len(keys) + 5) + "|"]

    def fmt_row(name, c, m):
        return (f"| {name} | " + " | ".join(f"{c[k]:.2f}" for k in keys) + " | "
                + " | ".join(f"{m[k]:.2f}" for k in keys)
                + f" | {c['MORD']-c['PiD']:+.2f} | {c['MORD']-c['base']:+.2f} | {m['MORD']-m['PiD']:+.2f} | {m['MORD']-m['base']:+.2f} |")

    for name, c, m in rows:
        out.append(fmt_row(name, c, m))
    stat = lambda f: (np.mean([f(r) for r in rows]), np.std([f(r) for r in rows], ddof=1) if len(rows) > 1 else 0.0)
    cells = [stat(lambda r, k=k: r[1][k]) for k in keys] + [stat(lambda r, k=k: r[2][k]) for k in keys] + [
        stat(lambda r: r[1]["MORD"] - r[1]["PiD"]), stat(lambda r: r[1]["MORD"] - r[1]["base"]),
        stat(lambda r: r[2]["MORD"] - r[2]["PiD"]), stat(lambda r: r[2]["MORD"] - r[2]["base"])]
    out.append("| **mean ± std** | " + " | ".join(f"{m:.2f} ± {s:.2f}" for m, s in cells) + " |")

    out += ["", "Per-generator clean Acc, mean ± std over runs", "",
            "| generator | MORD | PiD | baseline |", "|---|---:|---:|---:|"]
    for i, gname in enumerate(names):
        cell = lambda k: f"{np.mean([r[k][i] for r in gen_rows]):.1f} ± {np.std([r[k][i] for r in gen_rows], ddof=1) if len(gen_rows) > 1 else 0:.1f}"
        out.append(f"| {gname} | {cell('MORD')} | {cell('PiD')} | {cell('base')} |")
    text = "\n".join(out)
    print(text)
    if a.out:
        open(a.out, "w").write(f"# Seeds summary ({a.dir}); baseline = last tag of each run\n\n" + text + "\n")


if __name__ == "__main__":
    main()
