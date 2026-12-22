# -*- coding: utf-8 -*-
"""
Model selection check for the WildRF table (R1-2): validation-split accuracy / AP of
BCPR, PiD and MORD for every saved epoch of the WildRF run
(~/workspace/NPR-DeepfakeDetection-main2/checkpoints/wild), with the WildRF table
preprocessing (whole image resized to 256x256). Shows where each epoch ranks.
"""
import glob
import os
import re
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from branch_model import load_branch  # noqa: E402

RUN = os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/checkpoints/wild")
VAL = os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/datasets/WildRF/val")


NATIVE = "--native" in sys.argv   # training preprocessing (tile + center crop 256, no resize)


class DS(Dataset):
    def __init__(self):
        self.items = [(os.path.join(VAL, c, f), l) for l, c in ((0, "0_real"), (1, "1_fake"))
                      for f in sorted(os.listdir(os.path.join(VAL, c)))]
        if NATIVE:
            from ufd_ci import TF
            self.tf = TF
        else:
            self.tf = T.Compose([T.Resize((256, 256)), T.ToTensor()])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, l = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), l


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ld = DataLoader(DS(), batch_size=64, num_workers=4)
    X, Y = [], []
    for x, y in ld:
        X.append(x); Y.append(y)
    Y = torch.cat(Y).numpy()
    rows = []
    for ck in sorted(glob.glob(f"{RUN}/model_epoch_*.pth"), key=lambda p: int(re.findall(r"(-?\d+)\.pth", p)[0])):
        ep = int(re.findall(r"(-?\d+)\.pth", ck)[0])
        mb, mp = load_branch(ck, "bcpr", dev), load_branch(ck, "pid", dev)
        with torch.no_grad():
            lb = torch.cat([mb(x.to(dev))[:, 0].cpu() for x in X]).numpy()
            lp = torch.cat([mp(x.to(dev))[:, 0].cpu() for x in X]).numpy()
        pb, pp = 1 / (1 + np.exp(-lb)), 1 / (1 + np.exp(-lp))
        r = {"ep": ep, "bcpr": np.mean((lb > 0) == Y), "pid": np.mean((lp > 0) == Y),
             "mord": np.mean((lb + lp > 0) == Y), "mord_ap": average_precision_score(Y, 0.5 * pb + 0.5 * pp)}
        rows.append(r)
    out = ["epoch | BCPR val Acc | PiD val Acc | MORD val Acc | MORD val AP"]
    for key in ("mord", "mord_ap", "pid"):
        top = sorted(rows, key=lambda r: -r[key])[:5]
        rank91 = [r["ep"] for r in sorted(rows, key=lambda r: -r[key])].index(91) + 1
        out.append(f"\nTop 5 by {key}: " + ", ".join(f"ep{r['ep']}={r[key]*100:.2f}" for r in top)
                   + f"   | epoch 91 rank = {rank91} / {len(rows)}")
    for r in rows:
        if r["ep"] in (78, 91, 99):
            out.append(f"ep{r['ep']}: BCPR {r['bcpr']*100:.2f}  PiD {r['pid']*100:.2f}  MORD {r['mord']*100:.2f}  MORD AP {r['mord_ap']*100:.2f}")
    best = max(rows, key=lambda r: r["mord_ap"])
    out.append(f"\nSELECTED (best val MORD AP): epoch {best['ep']}  AP {best['mord_ap']*100:.2f}  Acc {best['mord']*100:.2f}")
    print("\n".join(out))
    name = "wild_val_scan_native.txt" if NATIVE else "wild_val_scan.txt"
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", name), "w").write(
        "\n".join(out) + "\n\n" + "\n".join(f"{r['ep']}\t{r['bcpr']:.4f}\t{r['pid']:.4f}\t{r['mord']:.4f}\t{r['mord_ap']:.4f}" for r in rows))


if __name__ == "__main__":
    main()
