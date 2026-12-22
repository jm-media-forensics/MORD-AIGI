"""Retrospective generator-disjoint development; never relabel prior tests unseen."""
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_encoded_sets import TRAIN, TEST, IMG_EXT
from make_symmetric_matched import convert
from followup_spec import DEVELOPMENT, SYM, CANDIDATES, save_json


def images(path):
    return sorted(p for p in Path(path).iterdir() if p.suffix.lower() in IMG_EXT)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = Path(DEVELOPMENT)
    if (out/'manifest.json').exists():
        print('Development manifest already complete', flush=True)
        return
    # Exclude the current training pool and every 800/class test identity,
    # including cross-generator duplicates of ImageNet real-image files.
    forbidden = set()
    for cls in ('0_real', '1_fake'):
        forbidden.update(digest(p) for p in images(Path(TRAIN)/cls))
        for gen in sorted(Path(TEST).iterdir()):
            if gen.is_dir():
                forbidden.update(digest(p) for p in images(gen/cls)[:800])
    selected, used = {}, set(forbidden)
    for cls in ('0_real', '1_fake'):
        selected[cls] = []
        for p in images(Path(TEST)/'biggan'/cls)[800:]:
            h = digest(p)
            if h in used:
                continue
            used.add(h)
            selected[cls].append((p, h))
            if len(selected[cls]) == 600:
                break
        assert len(selected[cls]) == 600, (cls, len(selected[cls]))
    references = [p for p, _ in selected['0_real']]
    random.Random(20261217).shuffle(references)
    records = []
    for cls in ('0_real', '1_fake'):
        folder = out/'dev/biggan'/cls
        folder.mkdir(parents=True, exist_ok=True)
        for i, (src, h) in enumerate(selected[cls]):
            dst = folder/(src.stem+'.jpg')
            ref = src if cls == '0_real' else references[i]
            error = convert((str(src), str(dst), str(ref)))
            if error:
                raise RuntimeError(error)
            records.append({'source': str(src), 'sha256': h, 'output': str(dst),
                            'jpeg_reference': str(ref), 'label': int(cls == '1_fake')})
    # Final selection report excludes both the development generator and the
    # SD1.4 training generator. Existing test outcomes have previously been seen.
    heldout = []
    for gen in sorted((Path(SYM)/'test').iterdir()):
        if gen.is_dir() and gen.name not in ('biggan', 'stable_diffusion_v_1_4'):
            dst = out/'evaluation'/gen.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(gen, target_is_directory=True)
            heldout.append(gen.name)
    save_json(out/'manifest.json', {
        'development_generator': 'biggan', 'train_generator': 'stable_diffusion_v_1_4',
        'development_counts': {'real': 600, 'fake': 600},
        'forbidden_original_content_hashes': len(forbidden), 'records': records,
        'evaluation_generators': heldout,
        'candidates': CANDIDATES, 'training_seeds': [1, 2, 3],
        'selection': 'Highest seed-1 clean development MORD probability-fusion AUROC; ties follow declared candidate order; no test metrics consulted by selection code.',
        'limitation': 'Retrospective generator-disjoint development check on a benchmark previously inspected. This is not a fresh untouched benchmark and does not undo original UFD selection bias.',
        'preprocessing': 'Same RGB/tile/resize256/paired-JPEG conversion as symmetric256; real own qtables, fake a permutation of development real qtables.',
    })
    print('Prepared 1200 development images, zero exact-content overlap with current train/test pool; evaluation generators:', heldout, flush=True)


if __name__ == '__main__':
    main()
