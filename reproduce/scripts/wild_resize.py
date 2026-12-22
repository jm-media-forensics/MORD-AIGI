# -*- coding: utf-8 -*-
"""
WildRF with one preprocessing for training, validation and test: every image is resized to
256x256 (torchvision Resize, bilinear, as in the WildRF evaluation), then
  train: RandomCrop(224) + horizontal flip;   val / test: the full 256x256 image.

  cache   resize every WildRF train/val/test image once and store it as lossless PNG
          (identical pixels to resizing on the fly), so training does not decode the
          2000-3000 px originals in every epoch
  train   train ONE branch (bcpr | pid) from scratch: Adam lr 1e-4 (as the submitted WildRF
          model), betas (0.9, 0.999), batch 64, lr x0.9 every 10 epochs, 100 epochs, seed 100,
          a checkpoint after every epoch
  scan    validation Acc / AP of BCPR, PiD and MORD (probability averaging) for every epoch,
          select the epoch with the best MORD AP

  python wild_resize.py cache
  python wild_resize.py train --branch bcpr --out checkpoints/wild_resize_bcpr
  python wild_resize.py scan --bcpr checkpoints/wild_resize_bcpr --pid checkpoints/wild_resize_pid
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from branch_model import SingleBranch, load_branch  # noqa: E402

SRC = os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/datasets/WildRF")
DST = "/mnt/data/reviewcode_data/wildrf256"
SPLITS = ["train/wild", "val", "test/facebook", "test/reddit", "test/twitter"]
RESIZE = T.Resize((256, 256))


def items(root):
    return [(os.path.join(root, c, f), l) for l, c in ((0, "0_real"), (1, "1_fake"))
            for f in sorted(os.listdir(os.path.join(root, c)))]


def cache():
    n = 0
    for s in SPLITS:
        for p, _ in items(os.path.join(SRC, s)):
            q = os.path.join(DST, s, os.path.basename(os.path.dirname(p)), os.path.splitext(os.path.basename(p))[0] + ".png")
            if os.path.exists(q):
                continue
            os.makedirs(os.path.dirname(q), exist_ok=True)
            RESIZE(Image.open(p).convert("RGB")).save(q)
            n += 1
    print(f"cached {n} images to {DST}")


class DS(Dataset):
    def __init__(self, root, train):
        self.items = items(root)
        self.tf = T.Compose([T.RandomCrop(224), T.RandomHorizontalFlip(), T.ToTensor()]) if train else T.ToTensor()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, l = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), l


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train(a):
    seed_all(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.txt"), "a")
    dl = DataLoader(DS(os.path.join(DST, "train/wild"), True), batch_size=64, shuffle=True, num_workers=8, drop_last=False)
    dev = "cuda"
    m = SingleBranch(a.branch).to(dev).train()
    opt = torch.optim.Adam(m.parameters(), lr=a.lr, betas=(0.9, 0.999))
    bce = nn.BCEWithLogitsLoss()
    for ep in range(a.epochs):
        t0, ls = time.time(), []
        for x, y in dl:
            loss = bce(m(x.to(dev))[:, 0], y.to(dev).float())
            opt.zero_grad(); loss.backward(); opt.step(); ls.append(loss.item())
        if ep % 10 == 0 and ep != 0:
            for g in opt.param_groups:
                g["lr"] *= 0.9
        torch.save({"model": m.state_dict(), "branch": a.branch, "epoch": ep}, os.path.join(a.out, f"model_epoch_{ep}.pth"))
        line = f"{time.strftime('%F %T')} epoch {ep} loss {np.mean(ls):.4f} {time.time() - t0:.0f}s"
        print(line, flush=True); log.write(line + "\n"); log.flush()
    json.dump({"branch": a.branch, "seed": a.seed, "epochs": a.epochs, "lr": a.lr}, open(os.path.join(a.out, "done.json"), "w"))


@torch.no_grad()
def logits(path, branch, X):
    m = load_branch(path, branch, "cuda")
    return torch.cat([m(x.cuda())[:, 0].cpu() for x in X]).numpy()


def scan(a):
    ds = DS(os.path.join(DST, "val"), False)
    X, Y = [], []
    for x, y in DataLoader(ds, batch_size=64, num_workers=4):
        X.append(x); Y.append(y)
    y = torch.cat(Y).numpy()
    sig = lambda z: 1 / (1 + np.exp(-z))
    rows = []
    for ep in range(a.epochs):
        lb = logits(os.path.join(a.bcpr, f"model_epoch_{ep}.pth"), "bcpr", X)
        lp = logits(os.path.join(a.pid, f"model_epoch_{ep}.pth"), "pid", X)
        pm = 0.5 * sig(lb) + 0.5 * sig(lp)
        rows.append(dict(ep=ep, bcpr=np.mean((lb > 0) == y), pid=np.mean((lp > 0) == y), mord=np.mean((pm > 0.5) == y),
                         mord_ap=average_precision_score(y, pm)))
    best = max(rows, key=lambda r: r["mord_ap"])
    for r in rows:
        print(f"epoch {r['ep']:3d}  val Acc B/P/M {r['bcpr']*100:.2f} {r['pid']*100:.2f} {r['mord']*100:.2f}  MORD AP {r['mord_ap']*100:.2f}")
    print(f"SELECTED (best val MORD AP): epoch {best['ep']}  AP {best['mord_ap']*100:.2f}  Acc {best['mord']*100:.2f}")


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("cmd", choices=["cache", "train", "scan"])
    pa.add_argument("--branch", choices=["bcpr", "pid"])
    pa.add_argument("--out")
    pa.add_argument("--bcpr"); pa.add_argument("--pid")
    pa.add_argument("--lr", type=float, default=1e-4)
    pa.add_argument("--epochs", type=int, default=100)
    pa.add_argument("--seed", type=int, default=100)
    a = pa.parse_args()
    {"cache": lambda: cache(), "train": lambda: train(a), "scan": lambda: scan(a)}[a.cmd]()
