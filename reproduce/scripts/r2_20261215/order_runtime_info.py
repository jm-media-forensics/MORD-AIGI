"""Record comparable software and source hashes for the split order experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import cv2
import numpy as np
import PIL
from PIL import features
import scipy
import torch
import torchvision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--compare')
    args = parser.parse_args()
    review = Path(__file__).resolve().parents[1]
    mord = Path.home()/'MORD-AIGI'
    sources = {
        'branch_model': review/'branch_model.py',
        'branch_trainer': review/'r2_20261215/train_branch_resumable.py',
        'baseline_trainer': review/'r2_20261215/train_symmetric_baseline.py',
        'MORD_network': mord/'networks/resnet.py',
        'MORD_training_options': mord/'train_robust_paired.py',
        'MORD_dataset': mord/'data/datasets_paired.py',
        'MORD_augment': mord/'data/robust_augment.py',
        'NPR_trainer_and_dataset': mord/'NPR/train_npr_paired.py',
        'NPR_network': mord/'NPR/networks/resnet.py',
    }
    runtime = {'python': platform.python_version(), 'torch': torch.__version__,
               'cuda_runtime': torch.version.cuda, 'torchvision': torchvision.__version__,
               'numpy': np.__version__, 'pillow': PIL.__version__,
               'jpeg_codec': features.version('jpg'), 'cv2': cv2.__version__,
               'scipy': scipy.__version__}
    record = {'runtime': runtime,
              'sources': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()},
              'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if args.compare:
        expected = json.loads(Path(args.compare).read_text())
        if expected['runtime'] != runtime or expected['sources'] != record['sources']:
            raise RuntimeError('Packed runtime/source differs from the lab reference: '+json.dumps(record))
    Path(args.out).write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
