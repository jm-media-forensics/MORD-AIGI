"""Choose the supported CUDA eigensolver, then run the unchanged trainer."""
import os
import runpy
import sys

import torch


torch.backends.cuda.preferred_linalg_library("magma")
script = os.path.join(os.path.dirname(__file__), "train_branch_resumable.py")
sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
