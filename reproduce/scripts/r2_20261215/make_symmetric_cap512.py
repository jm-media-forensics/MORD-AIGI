"""Symmetric cap-short-edge-at-512, crop-256, JPEG processing control.

Each real image is re-encoded with its own original quantization tables and
chroma subsampling. Each generated image is re-encoded with the table and
subsampling of the same paired real image used in V1. Both classes undergo
identical RGB decoding, tile-if-smaller-than-256, aspect-preserving bilinear
downsampling only if the short edge exceeds 512, center crop 256, and JPEG save.
Images whose short edge is <=512 are not interpolated. Cropping changes the
field of view relative to stretching the whole image to 256.
Original real JPEG compression history remains, so this is a final-pipeline
control rather than proof that all acquisition histories are matched.
"""

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, JpegImagePlugin, __version__ as pillow_version

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_encoded_sets import IMG_EXT, TEST, TRAIN, VAL  # noqa: E402

V1 = Path("/mnt/data/reviewcode_data/encctrl/v1")


def source_images(folder, cap):
    result = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)
    return result[:cap] if cap else result


def prepare_image(image):
    if min(image.size) < 256:
        width, height = image.size
        tiled = Image.new('RGB', (width * math.ceil(256 / width), height * math.ceil(256 / height)))
        for x in range(0, tiled.width, width):
            for y in range(0, tiled.height, height):
                tiled.paste(image, (x, y))
        image = tiled
    width, height = image.size
    if min(width, height) > 512:
        scale = 512 / min(width, height)
        image = image.resize((round(width*scale), round(height*scale)), Image.Resampling.BILINEAR)
    width, height = image.size
    left, top = (width-256)//2, (height-256)//2
    return image.crop((left, top, left+256, top+256))


def convert(job):
    source, output, reference = job
    try:
        with Image.open(source) as handle:
            image = handle.convert("RGB")
        image = prepare_image(image)
        with Image.open(reference) as handle:
            tables = handle.quantization
            subsampling = JpegImagePlugin.get_sampling(handle)
        if not tables:
            raise ValueError(f"Reference lacks JPEG quantization tables: {reference}")
        image.save(output, "JPEG", qtables=tables,
                   subsampling=subsampling if subsampling in (0, 1, 2) else 2,
                   progressive=False, optimize=False)
        return None
    except Exception as exc:
        return f"{source}: {exc}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-cap", type=int)
    parser.add_argument("--test-cap", type=int, default=800)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if (out / "manifest.json").exists():
        raise SystemExit(f"Already complete: {out / 'manifest.json'}")
    v1_manifest = json.loads((V1 / "manifest.json").read_text())
    pairing = v1_manifest["pairing"]
    plan = [("train/stable_diffusion_v_1_4", Path(TRAIN), args.train_cap),
            ("val/stable_diffusion_v_1_4", Path(VAL), None)]
    plan += [(f"test/{name}", Path(TEST) / name, args.test_cap)
             for name in sorted(os.listdir(TEST)) if (Path(TEST) / name).is_dir()]
    jobs, counts = [], {}
    for relative, source, cap in plan:
        counts[relative] = {}
        for cls in ("0_real", "1_fake"):
            originals = source_images(source / cls, cap)
            destination = out / relative / cls
            destination.mkdir(parents=True, exist_ok=True)
            names = [src.stem + ".jpg" for src in originals]
            if len(names) != len(set(names)):
                raise ValueError(f"Output filename collision: {relative}/{cls}")
            for src, name in zip(originals, names):
                reference = src if cls == "0_real" else Path(pairing[str(V1 / relative / cls / name)])
                jobs.append((str(src), str(destination / name), str(reference)))
            counts[relative][cls] = len(originals)
        print(relative, counts[relative], flush=True)
    with Pool(args.workers) as pool:
        errors = [error for error in pool.imap_unordered(convert, jobs, chunksize=24) if error]
    manifest = {
        "protocol": "symmetric_rgb_tile_if_short_edge_lt256_downsample_only_if_short_edge_gt512_bilinear_center_crop256_v1_paired_JPEG",
        "short_edge_cap": 512,
        "allow_upscaling": False,
        "output_size": [256, 256],
        "v1_pairing_manifest": str(V1 / "manifest.json"),
        "source": {"train": TRAIN, "val": VAL, "test": TEST},
        "test_cap_per_class_per_generator": args.test_cap,
        "train_cap_per_class": args.train_cap,
        "pillow_version": pillow_version,
        "counts": counts, "total": len(jobs), "n_errors": len(errors), "errors": errors[:50],
        "limitation": "Earlier JPEG history remains different. Center cropping changes field of view relative to the stretch256 control.",
    }
    destination = out / ("manifest_failed.json" if errors else "manifest.json")
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if errors:
        raise RuntimeError(f"{len(errors)} conversion errors; see {destination}")
    print(f"Completed {len(jobs)} images in {out}", flush=True)


if __name__ == "__main__":
    main()
