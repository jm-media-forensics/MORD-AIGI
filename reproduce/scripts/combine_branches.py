# -*- coding: utf-8 -*-
"""
Combine a BCPR branch and a PiD branch into one regular two-branch MORD checkpoint, so
any pairing can be run with the original ~/MORD-AIGI tools (eval_mord_all.py,
predict_mord.py). Each input may be a single-branch checkpoint from train_branch.py or a
two-branch MORD checkpoint (only the requested half is taken).

  python combine_branches.py --bcpr checkpoints/bcpr_s1/model_last.pth \
      --pid checkpoints/pid_s2/model_last.pth --out checkpoints/mord_bcpr-s1_pid-s2.pth
"""
import argparse

import torch

from branch_model import branch_keys, read_state_dict
from networks.resnet import resnet50


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--bcpr", required=True)
    pa.add_argument("--pid", required=True)
    pa.add_argument("--out", required=True)
    a = pa.parse_args()

    sd = {}
    sd.update(branch_keys(read_state_dict(a.bcpr)[0], "bcpr"))
    sd.update(branch_keys(read_state_dict(a.pid)[0], "pid"))
    resnet50(num_classes=1).load_state_dict(sd, strict=True)   # must form a complete MORD model
    torch.save({"model": sd, "combined_from": {"bcpr": a.bcpr, "pid": a.pid}}, a.out)
    print(f"saved {a.out}  (BCPR <- {a.bcpr}; PiD <- {a.pid})")


if __name__ == "__main__":
    main()
