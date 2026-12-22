import os
import random
import runpy
import sys

import numpy as np
import torch


random.seed(20261216)
np.random.seed(20261216)
torch.manual_seed(20261216)
torch.cuda.manual_seed_all(20261216)
torch.backends.cuda.preferred_linalg_library('magma')
script = os.path.join(os.path.dirname(__file__), '..', 'dump_logits.py')
sys.argv[0] = script
runpy.run_path(script, run_name='__main__')
