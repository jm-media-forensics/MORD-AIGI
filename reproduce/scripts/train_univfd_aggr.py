# -*- coding: utf-8 -*-
"""
Run ~/MORD-AIGI/UnivFD/train_univfd_genimage_mild.py with the "aggressive" augmentation
preset of NPR/train_npr_paired.py (JPEG QF 30-100 p0.7, blur sigma 0-3 p0.5,
resize 0.4-1.6 p0.5, noise sigma 0-0.04 p0.2; JPEG last), i.e. the same degradations
as the aggressive MORD / NPR runs. Both original scripts are imported unchanged; only
the UnivFD script's augmentation class and preset table are extended. Everything else
(frozen CLIP ViT-L/14 + linear head, Adam 1e-3, batch 64, early stopping on val
accuracy with one LR drop, fc_best.pth / fc_last.pth) follows the original UnivFD script.

  python train_univfd_aggr.py --aug aggressive --seed 1 --data_root /mnt/data/reviewcode_data/encctrl/v1 \
      --test_split none --output_dir checkpoints/univfd_encv1agg_s1
"""
import os
import sys

MORD = os.path.expanduser(os.environ.get("MORD_REPO", "~/MORD-AIGI"))
sys.path.insert(0, os.path.join(MORD, "NPR"))
sys.path.insert(0, os.path.join(MORD, "UnivFD"))

import train_npr_paired as npr  # noqa: E402
import train_univfd_genimage_mild as univ  # noqa: E402

univ.PRESETS["aggressive"] = dict(npr.PRESETS["aggressive"])
univ.RobustAugment = npr.RobustAugment       # supports blur / resize / noise / JPEG

if __name__ == "__main__":
    print(f"[train_univfd_aggr] aggressive preset: {univ.PRESETS['aggressive']}", flush=True)
    univ.main()
