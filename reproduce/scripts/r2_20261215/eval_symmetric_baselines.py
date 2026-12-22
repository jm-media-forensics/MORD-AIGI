"""Evaluate models on shared perturbed images with a repeatable noise seed."""
import random
import runpy
from pathlib import Path
import sys

import numpy as np
import torch

random.seed(20261216)
np.random.seed(20261216)
torch.manual_seed(20261216)
torch.cuda.manual_seed_all(20261216)
script = Path(__file__).resolve().parents[1]/'dump_logits.py'
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name='__main__')
