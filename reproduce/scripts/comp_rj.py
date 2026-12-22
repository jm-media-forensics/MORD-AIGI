# -*- coding: utf-8 -*-
"""
Sec. complementarity (R1-9, factual fix): Pearson r between the BCPR and PiD logits and the
Jaccard overlap of their error sets, computed for a given two-branch checkpoint on a given
real/fake folder pair (0_real / 1_fake). The submitted text quotes r=0.82, J=0.27 "on the SDv1.4
validation split", but those values came from two different WildRF logs; this recomputes them.

  python comp_rj.py --ckpt <two-branch .pth> --root <dir with 0_real,1_fake> [--resize] --tag name
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from branch_model import load_branch  # noqa: E402
from ufd_ci import TF, TF_RESIZE, IMG_EXT  # noqa: E402


class DS(Dataset):
    def __init__(self, root, tf):
        self.items = []
        for root_c, l in (("0_real", 0), ("1_fake", 1)):
            for dp, _, fs in os.walk(os.path.join(root, root_c)):
                self.items += [(os.path.join(dp, f), l) for f in sorted(fs) if os.path.splitext(f)[1].lower() in IMG_EXT]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, l = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), l


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--ckpt", required=True)
    pa.add_argument("--root", required=True)
    pa.add_argument("--resize", action="store_true", help="WildRF table preprocessing (Resize 256x256)")
    pa.add_argument("--tag", required=True)
    pa.add_argument("--pid_ckpt", default=None, help="PiD branch from a separate checkpoint")
    a = pa.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = DS(os.path.expanduser(a.root), TF_RESIZE if a.resize else TF)
    mb = load_branch(os.path.expanduser(a.ckpt), "bcpr", dev)
    mp = load_branch(os.path.expanduser(a.pid_ckpt or a.ckpt), "pid", dev)
    lb, lp, ys = [], [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=64, num_workers=8):
            x = x.to(dev)
            lb.append(mb(x)[:, 0].cpu().numpy()); lp.append(mp(x)[:, 0].cpu().numpy()); ys.append(y.numpy())
    lb, lp, y = np.concatenate(lb), np.concatenate(lp), np.concatenate(ys)
    eb, ep = (lb > 0) != y, (lp > 0) != y
    r = {"tag": a.tag, "n": int(len(y)), "pearson_r": float(np.corrcoef(lb, lp)[0, 1]),
         "jaccard": float((eb & ep).sum() / max((eb | ep).sum(), 1)),
         "acc_bcpr": float(1 - eb.mean()), "acc_pid": float(1 - ep.mean()),
         "acc_mord": float(np.mean((lb + lp > 0) == y)), "n_err_either": int((eb | ep).sum())}
    print(json.dumps(r))
    os.makedirs("results/comp_rj", exist_ok=True)
    json.dump(r, open(f"results/comp_rj/{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
