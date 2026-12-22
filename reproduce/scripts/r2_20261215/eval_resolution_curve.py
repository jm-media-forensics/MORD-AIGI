"""Keep the cached input side for residual detectors; retain native CLIP transform."""
import random
import sys
from pathlib import Path
import numpy as np
import torch
import torchvision.transforms as T
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import dump_logits as d
from gpu_lock import gpu_task

random.seed(20261216);np.random.seed(20261216);torch.manual_seed(20261216)
for kind in ('bcpr','pid','npr','freqnet'):d.TRANSFORMS[kind]=T.ToTensor()
with gpu_task():d.main()
