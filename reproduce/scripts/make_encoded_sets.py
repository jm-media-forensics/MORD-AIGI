# -*- coding: utf-8 -*-
"""
Encoding-matched copies of the GenImage SDv1.4 data for the shortcut control (R1-6).

In GenImage every real image is an ImageNet JPEG (QF 96 for ~84%, 4:4:4 chroma for ~88%,
~375x500 px) and every generated image is a PNG whose size depends on the generator
(SD 512, Midjourney 1024, ADM 256, BigGAN 128) -- see jpeg_stats.py.

  v1  "JPEG-matched": real images are left untouched (symlinked). Each generated image is
      paired with a randomly drawn real image of the same split / generator and saved as
      JPEG with that real image's exact quantization tables and chroma subsampling, so
      both classes are single-compressed JPEGs from the same encoder-setting distribution.
      (Checked: tables copied exactly; subsampling copied exactly except for the ~2.5% of
      real images with a layout PIL cannot write, e.g. 4:1:1, which are saved as 4:2:0.)
  v3  "same pipeline": both classes go through one identical pipeline:
      PIL decode -> RGB -> resize short side to 256 (bicubic, antialiased) ->
      center crop 256x256 -> JPEG QF 95, 4:2:0.
  v5  "same JPEG, native size": both classes: PIL decode -> RGB -> JPEG QF 98, 4:4:4,
      no resizing or cropping (keeps the generated images' low-level traces as far as a
      JPEG allows). Caveat: real images were already JPEG (mostly QF 96), so they become
      double-compressed with an aligned grid, while generated images are compressed once.

Both variants: decoded with PIL, saved by PIL without EXIF/ICC/metadata.

Splits written (same images as the experiments so far):
  train/stable_diffusion_v_1_4/{0_real,1_fake}   <- dataset_out/train (5400 + 5400)
  val/stable_diffusion_v_1_4/{0_real,1_fake}     <- GenImage val (600 + 600)
  test/<generator>/{0_real,1_fake}               <- Table 5 pool (first 800 + 800 per generator)

  python make_encoded_sets.py --variant v1 --out /mnt/data/reviewcode_data/encctrl/v1
"""
import argparse
import json
import os
import random
from multiprocessing import Pool

from PIL import Image, JpegImagePlugin

TRAIN = os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out/train/stable_diffusion_v_1_4")
VAL = "/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/val/stable_diffusion_v_1_4"
TEST = "/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SUBSAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}


def list_imgs(d, cap=None):
    fs = [f for f in sorted(os.listdir(d)) if os.path.splitext(f)[1].lower() in IMG_EXT]
    return fs[:cap] if cap else fs


def jobs_for(src, dst, cap, variant, rng):
    """Return (job list, summary) for one folder holding 0_real/ and 1_fake/."""
    reals = list_imgs(os.path.join(src, "0_real"), cap)
    fakes = list_imgs(os.path.join(src, "1_fake"), cap)
    jobs = []
    for f in reals:
        jobs.append(("real", os.path.join(src, "0_real", f), os.path.join(dst, "0_real", f), None))
    for f in fakes:
        ref = os.path.join(src, "0_real", rng.choice(reals)) if variant == "v1" else None
        out = os.path.join(dst, "1_fake", os.path.splitext(f)[0] + ".jpg")
        jobs.append(("fake", os.path.join(src, "1_fake", f), out, ref))
    return jobs, {"real": len(reals), "fake": len(fakes)}


def run_job(args):
    variant, (cls, src, dst, ref) = args
    try:
        if variant == "v1":
            if cls == "real":                       # untouched original bytes
                if not os.path.lexists(dst):
                    os.symlink(src, dst)
                return "ok"
            r = Image.open(ref)
            qtables, sub = r.quantization, JpegImagePlugin.get_sampling(r)
            im = Image.open(src).convert("RGB")
            im.save(dst, "JPEG", qtables=qtables, subsampling=sub if sub in SUBSAMPLING else 2)
            return "ok"
        if variant == "v5":                         # both classes, native size
            im = Image.open(src).convert("RGB")
            im.save(os.path.splitext(dst)[0] + ".jpg", "JPEG", quality=98, subsampling=0)
            return "ok"
        im = Image.open(src).convert("RGB")       # v3: identical pipeline for both classes
        w, h = im.size
        s = 256 / min(w, h)
        im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - 256) // 2, (h - 256) // 2
        im = im.crop((l, t, l + 256, t + 256))
        out = os.path.splitext(dst)[0] + ".jpg"
        im.save(out, "JPEG", quality=95, subsampling=2)
        return "ok"
    except Exception as e:
        return f"{src}: {e}"


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--variant", choices=["v1", "v3", "v5"], required=True)
    pa.add_argument("--out", required=True)
    pa.add_argument("--test_cap", type=int, default=800)
    pa.add_argument("--train_cap", type=int, default=None, help="for quick tests only")
    pa.add_argument("--workers", type=int, default=10)
    pa.add_argument("--seed", type=int, default=0)
    a = pa.parse_args()
    rng = random.Random(a.seed)

    plan = [("train/stable_diffusion_v_1_4", TRAIN, a.train_cap),
            ("val/stable_diffusion_v_1_4", VAL, None)]
    plan += [(f"test/{g}", os.path.join(TEST, g), a.test_cap)
             for g in sorted(os.listdir(TEST)) if os.path.isdir(os.path.join(TEST, g))]

    all_jobs, manifest = [], {"variant": a.variant, "seed": a.seed, "splits": {}}
    for rel, src, cap in plan:
        dst = os.path.join(a.out, rel)
        for c in ("0_real", "1_fake"):
            os.makedirs(os.path.join(dst, c), exist_ok=True)
        jobs, summary = jobs_for(src, dst, cap, a.variant, rng)
        all_jobs += jobs
        manifest["splits"][rel] = {"source": src, **summary}
        print(f"{rel:40s} real {summary['real']:6d}  fake {summary['fake']:6d}", flush=True)

    with Pool(a.workers) as pool:
        res = pool.map(run_job, [(a.variant, j) for j in all_jobs], chunksize=64)
    errors = [r for r in res if r != "ok"]
    manifest["n_images"] = len(all_jobs)
    manifest["errors"] = errors[:50]
    manifest["n_errors"] = len(errors)
    if a.variant == "v1":
        manifest["pairing"] = {j[2]: j[3] for j in all_jobs if j[0] == "fake"}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"done: {len(all_jobs)} images, {len(errors)} errors -> {a.out}")


if __name__ == "__main__":
    main()
