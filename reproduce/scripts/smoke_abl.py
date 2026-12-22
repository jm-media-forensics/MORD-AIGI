"""Checks the new BCPR switches: default cfg equals the original residual; the variants differ."""
import os
import sys

import torch

sys.path.insert(0, os.path.expanduser("~/reviewcode"))
import branch_model as bm  # noqa: E402

torch.manual_seed(0)
x = torch.rand(2, 3, 224, 224)
ref, _, _ = bm.ResNet.pca_block_round_residual_fast_accel_1stRGB_2ndPCA(None, x, bm.Q_BCPR, block=4)
for name, cfg in [("default", {}), ("no_quant_coef", {"quant_coef": False}), ("no_rescale", {"rescale": False}),
                  ("k2", {"block": 2}), ("k16", {"block": 16})]:
    r = bm.bcpr_residual_cfg(x, cfg)
    print(f"{name:14s} max|r-ref| {float((r - ref).abs().max()):.4g}  std(r) {float(r.std()):.4g}")
for name, cfg in [("k2", {"block": 2}), ("k16", {"block": 16})]:
    ref_k, _, _ = bm.ResNet.pca_block_round_residual_fast_accel_1stRGB_2ndPCA(None, x, bm.Q_BCPR, block=cfg["block"])
    print(f"{name} vs original code path: {float((bm.bcpr_residual_cfg(x, cfg) - ref_k).abs().max()):.4g}")
m = bm.SingleBranch("bcpr", bcpr_cfg={"quant_coef": False}).cuda().eval()
with torch.no_grad():
    print("forward ok", m(x.cuda()).shape)
