# -*- coding: utf-8 -*-
"""
Storage format / size of real vs generated images for every generator subset of a test
root (UFD = ForenSynths_test + DiffusionForensics, Self-Synthesis = selfgan). Reads only
file headers. Flags subsets where real and fake differ in format or in typical size.

  python format_check.py --root ~/workspace/NPR-DeepfakeDetection-main2/datasets/Generalization_Test \
      --sets ForenSynths_test DiffusionForensics selfgan --n 200
"""
import argparse
import collections
import os
import random

import numpy as np
from PIL import Image

from jpeg_stats import estimate_qf

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
REAL, FAKE = {"0_real", "real"}, {"1_fake", "fake"}


def collect(gen_dir):
    files = {"real": [], "fake": []}
    for dp, _d, fs in os.walk(gen_dir):
        parts = [p.lower() for p in dp.split(os.sep)]
        lbl = next(("real" if p in REAL else "fake" for p in reversed(parts) if p in REAL | FAKE), None)
        if lbl:
            files[lbl] += [os.path.join(dp, f) for f in fs if os.path.splitext(f)[1].lower() in IMG_EXT]
    return files


def describe(paths, n, rng):
    rng.shuffle(paths)
    fmt, sizes, qf = collections.Counter(), [], []
    for p in paths[:n]:
        try:
            im = Image.open(p)
        except Exception:
            fmt["unreadable"] += 1
            continue
        fmt[im.format] += 1
        sizes.append(im.size)
        if im.format == "JPEG":
            q = estimate_qf(im)
            if q:
                qf.append(q)
    w = [s[0] for s in sizes]; h = [s[1] for s in sizes]
    size_kinds = collections.Counter(f"{a}x{b}" for a, b in sizes).most_common(2)
    return {"n_total": len(paths), "format": dict(fmt), "median_wh": (int(np.median(w)), int(np.median(h))) if w else None,
            "top_sizes": size_kinds, "qf_median": int(np.median(qf)) if qf else None}


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--root", required=True)
    pa.add_argument("--sets", nargs="+", required=True)
    pa.add_argument("--n", type=int, default=200)
    a = pa.parse_args()
    rng = random.Random(0)
    for s in a.sets:
        sroot = os.path.join(a.root, s)
        print(f"\n===== {s}")
        for g in sorted(os.listdir(sroot)):
            gd = os.path.join(sroot, g)
            if not os.path.isdir(gd):
                continue
            f = collect(gd)
            r, k = describe(f["real"], a.n, rng), describe(f["fake"], a.n, rng)
            flag = []
            if set(r["format"]) != set(k["format"]):
                flag.append("FORMAT")
            if r["top_sizes"] and k["top_sizes"] and r["top_sizes"][0][0] != k["top_sizes"][0][0]:
                flag.append("SIZE")
            print(f"{g:16s} real n={r['n_total']:5d} {r['format']} {r['top_sizes']} qf={r['qf_median']} | "
                  f"fake n={k['n_total']:5d} {k['format']} {k['top_sizes']} qf={k['qf_median']}  {' '.join(flag)}")


if __name__ == "__main__":
    main()
