# -*- coding: utf-8 -*-
"""
R1-10 preparation:
  1. checks that bcpr_residual_cfg with the default config reproduces the original BCPR
     residual (ResNet.pca_block_round_residual_fast_accel_1stRGB_2ndPCA);
  2. estimates the fixed global color basis for the "fixed" variant: PCA of the pooled
     within-block (4x4) RGB covariance of 500 real training images of the format-matched
     set (resized to 256x256, as in training), saved as results/bcpr_fixed_V.json (columns =
     components, decreasing variance). Also prints the per-component std of the coefficients
     for the paper basis, the image-level basis and the fixed basis.

  python bcpr_variant_prep.py --real_dir /mnt/data/reviewcode_data/encctrl/v1/train/stable_diffusion_v_1_4/0_real
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from branch_model import ResNet, Q_BCPR, BLOCK_BCPR, bcpr_residual_cfg  # noqa: E402


def blocks(x, k=4):
    p = F.unfold(x, kernel_size=k, stride=k)
    B, _, nb = p.shape
    p = p.view(B, 3, k * k, nb).permute(0, 3, 1, 2).reshape(-1, 3, k * k)
    return p - p.mean(dim=2, keepdim=True)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--real_dir", required=True)
    pa.add_argument("--n", type=int, default=500)
    pa.add_argument("--out", default="results/bcpr_fixed_V.json")
    a = pa.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(0)
    files = sorted(os.listdir(a.real_dir))
    files = random.sample(files, min(a.n, len(files)))
    tf = T.Compose([T.Resize((256, 256)), T.ToTensor()])
    X = torch.stack([tf(Image.open(os.path.join(a.real_dir, f)).convert("RGB")) for f in files]).to(dev)

    r0, _, _ = ResNet.pca_block_round_residual_fast_accel_1stRGB_2ndPCA(None, X[:32], Q_BCPR, block=BLOCK_BCPR)
    r1 = bcpr_residual_cfg(X[:32], {})
    print(f"default cfg vs original residual: max |diff| = {(r0 - r1).abs().max().item():.3e}")

    Xc = blocks(X)
    cov = (torch.bmm(Xc, Xc.transpose(1, 2)) / (Xc.shape[2] - 1)).mean(0)
    w, V = torch.linalg.eigh(cov.double())
    V = V[:, torch.argsort(w, descending=True)].float()
    V = V * torch.sign(V[0:1, :] + 1e-12)        # deterministic signs (residual is sign invariant)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(V.cpu().tolist(), open(a.out, "w"))
    print("fixed basis (columns):\n", np.round(V.cpu().numpy(), 4))

    def coeff_std(Vb):
        Z = torch.bmm(Vb.transpose(1, 2), Xc)
        return Z.transpose(0, 1).reshape(3, -1).std(dim=1).cpu().numpy()

    C = torch.bmm(Xc, Xc.transpose(1, 2)) / (Xc.shape[2] - 1)
    ev, Vb = torch.linalg.eigh(C)
    Vb = torch.gather(Vb, 2, torch.argsort(ev, dim=1, descending=True).unsqueeze(1).expand(-1, 3, -1))
    print("coefficient std, block PCA :", np.round(coeff_std(Vb), 4), "(paper sigma = [0.08, 0.02, 0.01])")
    print("coefficient std, fixed basis:", np.round(coeff_std(V.expand(Xc.shape[0], 3, 3)), 4))


if __name__ == "__main__":
    main()
