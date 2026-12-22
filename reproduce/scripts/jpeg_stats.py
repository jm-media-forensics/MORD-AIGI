# -*- coding: utf-8 -*-
"""
Describe how real and generated images in a GenImage split are stored: format, JPEG
quality (estimated from the luminance quantization table against the IJG tables),
chroma subsampling, and size. Used to design the encoding-matched control (R1-6).

  python jpeg_stats.py --root /mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/train/stable_diffusion_v_1_4 --n 2000
"""
import argparse
import collections
import os
import random

import numpy as np
from PIL import Image, JpegImagePlugin

IJG_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                     14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def ijg_table(q):
    s = 5000 / q if q < 50 else 200 - 2 * q
    return np.clip(np.floor((IJG_LUMA * s + 50) / 100), 1, 255)


TABLES = {q: np.sort(ijg_table(q)) for q in range(1, 101)}


def estimate_qf(img):
    qt = getattr(img, "quantization", None)
    if not qt:
        return None
    t = np.sort(np.array(qt[0], dtype=np.float64))   # order-independent (zigzag vs natural)
    return min(TABLES, key=lambda q: np.abs(TABLES[q] - t).sum())


def describe(folder, n, rng):
    fs = sorted(os.listdir(folder))
    rng.shuffle(fs)
    fmt, qf, sub, short, long_ = collections.Counter(), [], collections.Counter(), [], []
    for f in fs[:n]:
        im = Image.open(os.path.join(folder, f))
        fmt[im.format] += 1
        w, h = im.size
        short.append(min(w, h)); long_.append(max(w, h))
        if im.format == "JPEG":
            q = estimate_qf(im)
            if q is not None:
                qf.append(q)
            sub[{0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(JpegImagePlugin.get_sampling(im), "other")] += 1
    out = {"n": min(n, len(fs)), "format": dict(fmt), "subsampling": dict(sub),
           "short_side_pct": np.percentile(short, [5, 25, 50, 75, 95]).astype(int).tolist(),
           "long_side_median": int(np.median(long_))}
    if qf:
        qf = np.array(qf)
        out["qf_pct"] = np.percentile(qf, [5, 25, 50, 75, 95]).astype(int).tolist()
        out["qf_top"] = collections.Counter(qf.tolist()).most_common(8)
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--root", required=True, help="folder with 0_real/ and 1_fake/")
    pa.add_argument("--n", type=int, default=2000)
    a = pa.parse_args()
    rng = random.Random(0)
    for sub in ("0_real", "1_fake"):
        print(sub, describe(os.path.join(a.root, sub), a.n, rng))


if __name__ == "__main__":
    main()
