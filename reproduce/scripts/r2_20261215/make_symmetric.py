"""Build the R2 symmetric final-processing control from the paper's source splits.

Both classes undergo PIL decode -> RGB -> tile-if-small -> bilinear resize to
256x256 -> PIL JPEG QF95, 4:2:0. The resize matches the MORD evaluation transform.
The source images' earlier acquisition and compression histories still differ.
"""

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, __version__ as pillow_version

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_encoded_sets import IMG_EXT, TEST, TRAIN, VAL  # noqa: E402


def images(folder, cap):
    found = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)
    return found[:cap] if cap else found


def convert(job):
    src, dst = job
    try:
        with Image.open(src) as source:
            image = source.convert("RGB")
        if min(image.size) < 256:
            width, height = image.size
            tiled = Image.new("RGB", (width * math.ceil(256 / width), height * math.ceil(256 / height)))
            for x in range(0, tiled.width, width):
                for y in range(0, tiled.height, height):
                    tiled.paste(image, (x, y))
            image = tiled
        image = image.resize((256, 256), Image.Resampling.BILINEAR)
        image.save(dst, "JPEG", quality=95, subsampling=2, progressive=False, optimize=False)
        return None
    except Exception as exc:
        return f"{src}: {exc}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-cap", type=int)
    parser.add_argument("--test-cap", type=int, default=800)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    target = Path(args.out).resolve()
    if (target / "manifest.json").exists():
        raise SystemExit(f"Already complete: {target / 'manifest.json'}")
    plan = [("train/stable_diffusion_v_1_4", Path(TRAIN), args.train_cap),
            ("val/stable_diffusion_v_1_4", Path(VAL), None)]
    plan += [(f"test/{name}", Path(TEST) / name, args.test_cap)
             for name in sorted(os.listdir(TEST)) if (Path(TEST) / name).is_dir()]

    jobs = []
    counts = {}
    for relative, source, cap in plan:
        counts[relative] = {}
        for cls in ("0_real", "1_fake"):
            originals = images(source / cls, cap)
            output = target / relative / cls
            output.mkdir(parents=True, exist_ok=True)
            names = [p.stem + ".jpg" for p in originals]
            if len(names) != len(set(names)):
                raise ValueError(f"Output filename collision: {source / cls}")
            jobs.extend((str(src), str(output / name)) for src, name in zip(originals, names))
            counts[relative][cls] = len(originals)
        print(relative, counts[relative], flush=True)

    with Pool(args.workers) as pool:
        errors = [error for error in pool.imap_unordered(convert, jobs, chunksize=32) if error]
    manifest = {
        "protocol": "symmetric_rgb_tile_if_small_resize_256x256_bilinear_jpeg_q95_420",
        "source": {"train": TRAIN, "val": VAL, "test": TEST},
        "test_cap_per_class_per_generator": args.test_cap,
        "train_cap_per_class": args.train_cap,
        "pillow_version": pillow_version,
        "counts": counts,
        "total": len(jobs),
        "errors": errors[:50],
        "n_errors": len(errors),
        "limitation": "Real source JPEGs retain previous compression history; generated source PNGs do not.",
    }
    if errors:
        with open(target / "manifest_failed.json", "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
        raise RuntimeError(f"{len(errors)} conversion errors; see manifest_failed.json")
    with open(target / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Completed {len(jobs)} images in {target}", flush=True)


if __name__ == "__main__":
    main()
