# -*- coding: utf-8 -*-
"""
Run ~/MORD-AIGI/train_robust_paired.py with a chosen random seed (checklist 0.3).

The original script hard-codes seed_torch(100). This wrapper imports it unchanged,
replaces seed_torch with a version that uses --seed, and calls its main(). All other
arguments are passed through. Checkpoints go to ./checkpoints/<name> under the
current directory (run from ~/reviewcode).

  cd ~/reviewcode
  python train_mord_seed.py --seed 2 --name mord_sdv4_mild_s2 \
      --dataroot ~/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out/ \
      --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 \
      --cropSize 224 --aug_preset mild
"""
import argparse
import os
import sys

MORD = os.path.expanduser(os.environ.get("MORD_REPO", "~/MORD-AIGI"))
sys.path.insert(0, MORD)


def main():
    pa = argparse.ArgumentParser(add_help=False)
    pa.add_argument("--seed", type=int, required=True)
    a, rest = pa.parse_known_args()
    sys.argv = [os.path.join(MORD, "train_robust_paired.py")] + rest

    import train_robust_paired as trp
    orig = trp.seed_torch
    trp.seed_torch = lambda seed=100: orig(a.seed)
    print(f"[train_mord_seed] seed = {a.seed} (original script uses 100)")
    trp.main()


if __name__ == "__main__":
    main()
