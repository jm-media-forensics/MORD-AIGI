# -*- coding: utf-8 -*-
"""Symmetric final-processing copy of the SDv1.4 data (SYM control, Section 4.4).

Both classes go through the same final pipeline: PIL decode -> RGB -> tile if the
shorter side is below 256 -> bilinear resize to 256x256 -> JPEG. Each real image is
saved with its own quantization tables and chroma subsampling; each generated image
is saved with the tables and subsampling of the real image it was paired with in the
format-matched (FM) copy, so the final JPEG settings follow the same distribution in
both classes. Images are written by PIL without metadata.

The earlier compression and acquisition histories of the source images still differ
(real images were JPEG-compressed before, generated PNGs were not), so SYM controls
the final processing, not the whole history.

Run make_format_matched.py first; its manifest.json provides the pairing.

  python make_symmetric.py --train /data/genimage_sdv14/train/stable_diffusion_v_1_4 \
      --val /data/genimage/val/stable_diffusion_v_1_4 --test /data/genimage/test \
      --fm /data/format_matched --out /data/symmetric
"""
import argparse
import json
import math
import os
from multiprocessing import Pool

from PIL import Image, JpegImagePlugin, __version__ as pillow_version

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SIZE = 256


def list_imgs(d, cap=None):
    fs = [f for f in sorted(os.listdir(d)) if os.path.splitext(f)[1].lower() in IMG_EXT]
    return fs[:cap] if cap else fs


def convert(job):
    src, dst, ref = job
    try:
        img = Image.open(src).convert("RGB")
        if min(img.size) < SIZE:
            w, h = img.size
            tiled = Image.new("RGB", (w * math.ceil(SIZE / w), h * math.ceil(SIZE / h)))
            for x in range(0, tiled.width, w):
                for y in range(0, tiled.height, h):
                    tiled.paste(img, (x, y))
            img = tiled
        img = img.resize((SIZE, SIZE), Image.BILINEAR)
        r = Image.open(ref)
        qtables, sub = r.quantization, JpegImagePlugin.get_sampling(r)
        if not qtables:
            raise ValueError(f"reference has no JPEG quantization tables: {ref}")
        img.save(dst, "JPEG", qtables=qtables, subsampling=sub if sub in (0, 1, 2) else 2,
                 progressive=False, optimize=False)
        return "ok"
    except Exception as e:
        return f"{src}: {e}"


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--train", required=True, help="training folder with 0_real/ and 1_fake/")
    pa.add_argument("--val", required=True, help="validation folder with 0_real/ and 1_fake/")
    pa.add_argument("--test", required=True, help="folder with one sub-folder per test generator")
    pa.add_argument("--fm", required=True, help="output folder of make_format_matched.py (for the pairing)")
    pa.add_argument("--out", required=True)
    pa.add_argument("--test_cap", type=int, default=800)
    pa.add_argument("--workers", type=int, default=4)
    a = pa.parse_args()

    fm = json.load(open(os.path.join(a.fm, "manifest.json")))
    # FM keys end in <split>/<folder>/1_fake/<name>.jpg; values are the paired real source images
    pairing = {"/".join(k.replace("\\", "/").split("/")[-4:]): v for k, v in fm["pairing"].items()}

    plan = [("train/stable_diffusion_v_1_4", a.train, None), ("val/stable_diffusion_v_1_4", a.val, None)]
    plan += [(f"test/{g}", os.path.join(a.test, g), a.test_cap)
             for g in sorted(os.listdir(a.test)) if os.path.isdir(os.path.join(a.test, g))]

    jobs, counts = [], {}
    for rel, src, cap in plan:
        counts[rel] = {}
        for c in ("0_real", "1_fake"):
            dst = os.path.join(a.out, rel, c)
            os.makedirs(dst, exist_ok=True)
            names = list_imgs(os.path.join(src, c), cap)
            outs = [os.path.splitext(f)[0] + ".jpg" for f in names]
            if len(set(outs)) != len(outs):
                raise ValueError(f"output name collision in {rel}/{c}")
            for f, o in zip(names, outs):
                s = os.path.join(src, c, f)
                ref = s if c == "0_real" else pairing[f"{rel}/{c}/{o}"]
                jobs.append((s, os.path.join(dst, o), ref))
            counts[rel][c] = len(names)
        print(f"{rel:40s} real {counts[rel]['0_real']:6d}  fake {counts[rel]['1_fake']:6d}", flush=True)

    with Pool(a.workers) as pool:
        res = pool.map(convert, jobs, chunksize=24)
    errors = [r for r in res if r != "ok"]
    manifest = {"protocol": "symmetric: RGB, tile if small, bilinear 256x256, JPEG with the FM-paired tables",
                "pillow_version": pillow_version, "test_cap_per_class_per_generator": a.test_cap,
                "counts": counts, "n_images": len(jobs), "n_errors": len(errors), "errors": errors[:50]}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"done: {len(jobs)} images, {len(errors)} errors -> {a.out}")


if __name__ == "__main__":
    main()
