"""Choose the supported CUDA eigensolver, then run the unchanged evaluator."""
import os
import runpy
import sys

import torch


torch.backends.cuda.preferred_linalg_library("magma")
script = os.path.join(os.path.dirname(__file__), "..", "dump_logits.py")
sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
