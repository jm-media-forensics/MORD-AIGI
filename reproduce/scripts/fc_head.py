# -*- coding: utf-8 -*-
"""
Trainable fusion baseline (FC head) on frozen branches: a Linear(2, 1) layer on the two branch
logits, trained with BCE on the training split of the experiment, as in
~/MORD-AIGI/main_table_protocol/train_fc_ensemble.py (feature_mode branch_logits, Adam lr 1e-3,
batch 32, seed 100). The branches are those of the final-epoch checkpoint used in the tables;
the head of the final training epoch is used (the validation splits are saturated).

Training images use the training pipeline of the experiment (tile + random crop 224 + flip,
main_table_protocol data loader). Evaluation applies the head to the test-set branch logits saved
by ufd_ci.py for the same checkpoint (results/ufd_ci/<tag>_<set>.npz), so the FC head and
probability averaging are compared on identical logits.

  python fc_head.py --set ufd --ckpt <ProGAN final-epoch ckpt> --npz results/ufd_ci/last_epoch_ufd.npz --epochs 3
  python fc_head.py --set genimage --ckpt <GenImage final-epoch ckpt> --npz results/ufd_ci/table4_genimage.npz --epochs 20
"""
import argparse
import json
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.path.join(os.path.expanduser(os.environ.get("MORD_REPO", "~/MORD-AIGI")), "main_table_protocol")
sys.path.insert(0, MT)
from data import create_dataloader  # noqa: E402
sys.path.insert(0, HERE)
from branch_model import load_branch  # noqa: E402

DATA = {
    "ufd": (os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/datasets/ForenSynths_train_val/train"),
            ["car", "cat", "chair", "horse"]),
    "genimage": (os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out/train"),
                 ["stable_diffusion_v_1_4"]),
}


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--set", choices=list(DATA), required=True)
    pa.add_argument("--ckpt", required=True)
    pa.add_argument("--npz", required=True)
    pa.add_argument("--epochs", type=int, default=3)
    pa.add_argument("--out", default="results/fc_head")
    a = pa.parse_args()
    seed_all(100)
    root, classes = DATA[a.set]
    opt = SimpleNamespace(mode="binary", dataroot=root, classes=classes, isTrain=True, class_bal=False,
                          serial_batches=False, batch_size=32, num_threads=8, loadSize=256, cropSize=224,
                          no_resize=False, no_crop=False, no_flip=False, rz_interp=["bilinear"], blur_prob=0.0,
                          blur_sig=[1.0], jpg_prob=0.0, jpg_method=["cv2"], jpg_qual=[75])
    loader = create_dataloader(opt)
    dev = "cuda"
    mb, mp = load_branch(os.path.expanduser(a.ckpt), "bcpr", dev), load_branch(os.path.expanduser(a.ckpt), "pid", dev)
    head = nn.Linear(2, 1).to(dev)
    optim = torch.optim.Adam(head.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss()
    print(f"[fc_head] {a.set}: {len(loader.dataset)} training images, {a.epochs} epochs", flush=True)
    for ep in range(a.epochs):
        tot, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev).float()
            with torch.no_grad():
                f = torch.cat([mb(x), mp(x)], 1)
            loss = bce(head(f)[:, 0], y)
            optim.zero_grad(); loss.backward(); optim.step()
            tot += loss.item() * len(y); n += len(y)
        print(f"epoch {ep} loss {tot / n:.4f} head w={head.weight.data.cpu().numpy().ravel()} b={head.bias.item():.3f}", flush=True)

    z = np.load(a.npz)
    names = sorted({k.split("__")[0] for k in z.files}, key=lambda s: z.files.index(f"{s}__lb"))
    W, b = head.weight.data.cpu().numpy().ravel(), head.bias.item()
    sig = lambda v: 1 / (1 + np.exp(-v.astype(np.float64)))
    rows = {}
    for nme in names:
        lb, lp, y = z[f"{nme}__lb"], z[f"{nme}__lp"], z[f"{nme}__y"]
        s_fc = W[0] * lb + W[1] * lp + b
        p_avg = 0.5 * sig(lb) + 0.5 * sig(lp)
        rows[nme] = dict(fc=(np.mean((s_fc > 0) == y), average_precision_score(y, s_fc)),
                         mord=(np.mean((p_avg > 0.5) == y), average_precision_score(y, p_avg)))
    m = {k: (np.mean([r[k][0] for r in rows.values()]) * 100, np.mean([r[k][1] for r in rows.values()]) * 100) for k in ("fc", "mord")}
    print(f"[{a.set}] FC head  mAcc {m['fc'][0]:.2f}  mAP {m['fc'][1]:.2f}")
    print(f"[{a.set}] MORD     mAcc {m['mord'][0]:.2f}  mAP {m['mord'][1]:.2f}")
    os.makedirs(a.out, exist_ok=True)
    json.dump({"set": a.set, "ckpt": a.ckpt, "epochs": a.epochs, "w": W.tolist(), "b": b, "mean": m,
               "per_subset": {k: {kk: list(vv) for kk, vv in v.items()} for k, v in rows.items()}},
              open(os.path.join(a.out, f"fc_head_{a.set}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
