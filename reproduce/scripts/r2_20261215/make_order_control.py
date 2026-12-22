"""Paired JPEG/resize-order data with fixed source regions and encoder settings."""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
from multiprocessing import Pool
import sys

import numpy as np
from PIL import Image, JpegImagePlugin, __version__ as PILLOW_VERSION

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_encoded_sets import IMG_EXT, TEST, TRAIN, VAL

V1 = Path('/mnt/data/reviewcode_data/encctrl/v1')
ARMS = ('jpeg_then_resize', 'resize_then_jpeg')


def fixed_region(image):
    original_size = image.size
    if min(image.size) < 256:
        width, height = image.size
        tiled = Image.new('RGB', (width*math.ceil(256/width), height*math.ceil(256/height)))
        for x in range(0, tiled.width, width):
            for y in range(0, tiled.height, height):
                tiled.paste(image, (x, y))
        image = tiled
    edge = min(512, *image.size)
    left, top = (image.width-edge)//2, (image.height-edge)//2
    box = (left, top, left+edge, top+edge)
    return image.crop(box), {'original_size': original_size, 'padded_size': image.size, 'crop_box': box}


def jpeg_roundtrip(image, tables, sampling):
    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', qtables=tables, subsampling=sampling,
               progressive=False, optimize=False)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        if decoded.quantization != tables or JpegImagePlugin.get_sampling(decoded) != sampling:
            raise ValueError('JPEG encoder did not retain requested parameters')
        return decoded.convert('RGB')


def process_pair(region, tables, sampling):
    a = jpeg_roundtrip(region, tables, sampling).resize((256, 256), Image.Resampling.BILINEAR)
    b = jpeg_roundtrip(region.resize((256, 256), Image.Resampling.BILINEAR), tables, sampling)
    return a, b


def build_pair(job):
    source, reference, relative, output = job
    try:
        with Image.open(source) as handle:
            region, geometry = fixed_region(handle.convert('RGB'))
        with Image.open(reference) as handle:
            tables = handle.quantization
            original_sampling = JpegImagePlugin.get_sampling(handle)
        sampling = original_sampling if original_sampling in (0, 1, 2) else 2
        if not tables:
            raise ValueError('Reference JPEG has no quantization tables')
        images = process_pair(region, tables, sampling)
        for arm, image in zip(ARMS, images):
            destination = Path(output)/arm/relative
            temporary = str(destination)+'.tmp'
            image.save(temporary, 'PNG', compress_level=3)
            os.replace(temporary, destination)
        difference = np.asarray(images[0], dtype=np.int16)-np.asarray(images[1], dtype=np.int16)
        record = {'source': source, 'reference_jpeg': reference, 'relative': relative,
                  'geometry': geometry, 'subsampling': sampling,
                  'source_reference_subsampling': original_sampling,
                  'qtables_sha256': hashlib.sha256(json.dumps(tables, sort_keys=True).encode()).hexdigest(),
                  'mean_absolute_pixel_difference': float(np.abs(difference).mean()),
                  'identical_pixels': bool(not difference.any())}
        if region.size == (256, 256) and difference.any():
            raise ValueError('Identity resize must yield identical paired outputs')
        return record
    except Exception as error:
        return {'error': f'{source}: {error}'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    output = Path(args.out).resolve()
    if (output/'manifest.json').exists():
        print('Dataset already complete', flush=True)
        return
    pairing = json.loads((V1/'manifest.json').read_text())['pairing']
    splits = [('train/stable_diffusion_v_1_4', Path(TRAIN), None),
              ('val/stable_diffusion_v_1_4', Path(VAL), None)]
    splits += [(f'test/{name}', Path(TEST)/name, 800)
               for name in sorted(os.listdir(TEST)) if (Path(TEST)/name).is_dir()]
    jobs, counts = [], {}
    for split, root, cap in splits:
        counts[split] = {}
        for category in ('0_real', '1_fake'):
            files = sorted(p for p in (root/category).iterdir() if p.suffix.lower() in IMG_EXT)
            files = files[:cap] if cap else files
            counts[split][category] = len(files)
            for arm in ARMS:
                (output/arm/split/category).mkdir(parents=True, exist_ok=True)
            if len({p.stem for p in files}) != len(files):
                raise ValueError(f'Stem collisions in {root/category}')
            for source in files:
                relative = str(Path(split)/category/(source.stem+'.png'))
                reference = source if category == '0_real' else Path(
                    pairing[str(V1/split/category/(source.stem+'.jpg'))])
                jobs.append((str(source), str(reference), relative, str(output)))
        print(split, counts[split], flush=True)
    records, errors = [], []
    with Pool(args.workers) as pool:
        for index, record in enumerate(pool.imap_unordered(build_pair, jobs, chunksize=16), 1):
            if 'error' in record:
                errors.append(record['error'])
            else:
                records.append(record)
            if index % 1000 == 0:
                print(f'Built {index}/{len(jobs)} pairs', flush=True)
    records.sort(key=lambda record: record['relative'])
    manifest = {'protocol': 'fixed_center_square_roi_up_to512_same_JPEG_parameters_order_only',
                'arms': list(ARMS), 'output_format': 'lossless_RGB_PNG', 'output_size': [256, 256],
                'resize_interpolation': 'bilinear', 'counts': counts, 'total_pairs': len(jobs),
                'n_errors': len(errors), 'errors': errors[:50], 'pillow_version': PILLOW_VERSION,
                'rng_policy': 'deterministic_crop_and_V1_fixed_reference_pairing',
                'region_edge_counts': dict(Counter(r['geometry']['crop_box'][2]-r['geometry']['crop_box'][0]
                                                  for r in records)),
                'identical_output_pairs': sum(r['identical_pixels'] for r in records),
                'records': records,
                'limitation': 'Earlier acquisition/JPEG history remains. ROI sizes differ across sources but are identical between paired arms.'}
    name = 'manifest_failed.json' if errors else 'manifest.json'
    (output/name).write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    if errors:
        raise RuntimeError(f'{len(errors)} pair conversion errors')
    print(f'Completed {len(records)} pairs ({2*len(records)} PNG files)', flush=True)


if __name__ == '__main__':
    main()
