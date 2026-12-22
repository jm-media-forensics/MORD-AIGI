# -*- coding: utf-8 -*-
"""
R2-2: evaluate the existing block-size (k) and coefficient-step (q) ablation checkpoints
on the ProGAN validation split (ForenSynths_train_val/val, the 4 training classes), i.e.
data disjoint from every test benchmark, to show which setting a validation-based choice
would pick. BCPR branch only (the ablation runs trained BCPR), main_table test
preprocessing (tile-if-small -> CenterCrop 256). Uses the configurable BCPR of
/mnt/data/recert/mord_repro/paper/bcpr_config.py.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageFile
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True
REPRO = "/mnt/data/recert/mord_repro/paper"
sys.path.insert(0, REPRO)
from bcpr_config import BCPRConfig, build_model, load_state  # noqa: E402

C = os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/checkpoints")
MAIN = f"{C}/4class-resnet-car-cat-chair-horse-usetwomodelbig0.13New/model_mord_merged.pth"
RUNS = [  # (label, checkpoint, BCPRConfig kwargs)
    ("k=2", f"{C}/blockk=2/model_epoch_last.pth", dict(block=2)),
    ("k=4 (paper)", MAIN, dict()),
    ("k=8", f"{C}/ablationk=8/model_epoch_last.pth", dict(block=8)),
    ("k=16", f"{C}/blockis16/model_epoch_last.pth", dict(block=16)),
    ("k=32", f"{C}/kequals32/model_epoch_last.pth", dict(block=32)),
    ("q=0.006", f"{C}/q0.006/model_epoch_36.pth", dict(q=0.006)),
    ("q=0.012", f"{C}/qtimes2/model_epoch_40.pth", dict(q=0.012)),
    ("q=0.018", f"{C}/qtimes3/model_epoch_32.pth", dict(q=0.018)),
    ("q=0.024 (paper)", MAIN, dict()),
    ("q=0.03", f"{C}/qtimes6/model_epoch_41.pth", dict(q=0.03)),
]


def tile(im, s=256):
    if min(im.size) >= s:
        return im
    w, h = im.size
    out = Image.new("RGB", (w * -(-s // w), h * -(-s // h)))
    for x in range(0, out.size[0], w):
        for y in range(0, out.size[1], h):
            out.paste(im, (x, y))
    return out


class ValDS(Dataset):
    def __init__(self, root, cap):
        self.items = []
        for cls in ("car", "cat", "chair", "horse"):
            for lbl, sub in ((0, "0_real"), (1, "1_fake")):
                d = os.path.join(root, cls, sub)
                fs = sorted(os.listdir(d))[:cap] if cap else sorted(os.listdir(d))
                self.items += [(os.path.join(d, f), lbl) for f in fs]
        self.tf = T.Compose([T.Lambda(tile), T.CenterCrop(256), T.ToTensor()])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--val_root", default=os.path.expanduser(
        "~/workspace/NPR-DeepfakeDetection-main2/datasets/ForenSynths_train_val/val"))
    pa.add_argument("--cap", type=int, default=None)
    pa.add_argument("--out", default="results/kq_val.md")
    a = pa.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ld = DataLoader(ValDS(a.val_root, a.cap), batch_size=64, num_workers=8)
    lines = [f"# k / q ablation checkpoints on the ProGAN validation split ({len(ld.dataset)} images), BCPR branch",
             "", "| setting | checkpoint | val Acc (%) | val AP (%) |", "|---|---|---:|---:|"]
    for label, ck, kw in RUNS:
        model = load_state(build_model(BCPRConfig(**kw), "main_table"), ck, dev)
        L, Y = [], []
        with torch.no_grad():
            for x, y in ld:
                L.append(model(x.to(dev))[:, 0].cpu().numpy()); Y.append(y.numpy())
        l, y = np.concatenate(L), np.concatenate(Y)
        acc, ap = np.mean((l > 0) == y) * 100, average_precision_score(y, l) * 100
        lines.append(f"| {label} | {os.path.relpath(ck, C)} | {acc:.2f} | {ap:.2f} |")
        print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
