# -*- coding: utf-8 -*-
"""
R1-5: sensitivity of BCPR to the eigensolver. Re-runs the UFD / Self-Synthesis evaluation of
ufd_ci.py with torch.linalg.eigh replaced by one of

  fp64   eigendecomposition in float64 (reference solver precision)
  flip   random sign flip of every eigenvector (should change nothing: the residual is
         invariant to eigenvector signs because rounding is an odd function)
  jitter covariance perturbed by symmetric noise of relative size 1e-3 (scaled by the block
         variance), which rotates nearly degenerate eigenspaces

and also reports how often blocks are nearly degenerate (relative eigengap < 1e-2) or constant.

  python eig_stability.py --mode fp64 --ckpt <merged ckpt> --tag eig_fp64
"""
import argparse
import sys

import torch

_orig = torch.linalg.eigh
STATS = {"blocks": 0, "near_degenerate": 0, "constant": 0}


def make_eigh(mode, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def eigh(C, *args, **kw):
        tr = C.diagonal(dim1=-2, dim2=-1).sum(-1)
        if mode == "jitter":
            E = torch.randn(C.shape, generator=g).to(C.device, C.dtype)
            E = 0.5 * (E + E.transpose(-1, -2))
            C = C + 1e-3 * (tr / 3)[..., None, None] * E
        if mode == "fp64":
            w, V = _orig(C.double(), *args, **kw)
            w, V = w.to(C.dtype), V.to(C.dtype)
        else:
            w, V = _orig(C, *args, **kw)
        if mode == "flip":
            s = (torch.randint(0, 2, V.shape[:-2] + (1, V.shape[-1]), generator=g) * 2 - 1).to(V.device, V.dtype)
            V = V * s
        ws = torch.sort(w, dim=-1, descending=True).values
        scale = ws[..., :1].clamp_min(1e-12)
        gap = torch.minimum(ws[..., 0] - ws[..., 1], ws[..., 1] - ws[..., 2]) / scale[..., 0]
        STATS["blocks"] += int(w.shape[0])
        STATS["constant"] += int((tr <= 1e-10).sum())
        STATS["near_degenerate"] += int(((gap < 1e-2) & (tr > 1e-10)).sum())
        return w, V
    return eigh


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--mode", choices=["fp64", "flip", "jitter"], required=True)
    a, rest = pa.parse_known_args()
    torch.linalg.eigh = make_eigh(a.mode)
    sys.argv = [sys.argv[0]] + rest
    import ufd_ci
    ufd_ci.main()
    b = max(STATS["blocks"], 1)
    print(f"[{a.mode}] blocks {STATS['blocks']}  near-degenerate {STATS['near_degenerate']/b*100:.3f}%  "
          f"constant {STATS['constant']/b*100:.3f}%")
