# -*- coding: utf-8 -*-
"""
Single-branch MORD model: only the BCPR branch or only the PiD branch.

Built from the original ~/MORD-AIGI/networks/resnet.py (imported, not modified): the
branch's sub-modules are taken from a freshly initialised ResNet, and forward() repeats
exactly what ResNet.forward() does for that branch (same residual, same input scaling
x * 3.464 / q, same truncated ResNet, same head). Parameter names are identical to the
two-branch model, so

  * a branch checkpoint saved by train_branch.py can be combined with any other branch
    into a regular two-branch MORD checkpoint (combine_branches.py), and
  * a branch can be read out of an existing two-branch checkpoint (load_branch()).
"""
import os
import sys

import torch
import torch.nn as nn

MORD = os.path.expanduser(os.environ.get("MORD_REPO", "~/MORD-AIGI"))
sys.path.insert(0, MORD)
from networks.resnet import ResNet, resnet50  # noqa: E402

BRANCH_MODULES = {
    "bcpr": ("conv1", "bn1", "layer1", "layer2", "fc1"),
    "pid": ("conv1_2", "bn1_2", "layer1_2", "layer2_2", "fc1_2"),
}
Q_BCPR = 0.006 * 4      # as in ResNet.forward
BLOCK_BCPR = 4
Q_PID = 0.004


BCPR_DEFAULT = dict(q_v=0.01, quant_v=True, sigma=(0.08, 0.02, 0.01), sigma_p=(0.2, 0.05, 0.05),
                    basis="block", fixed_V=None)


def _eigh_bounded(cov, max_batch=262144):
    """Bound cuSOLVER workspace/batch size, preserving each 3x3 PCA problem."""
    if len(cov) <= max_batch:
        return torch.linalg.eigh(cov)
    parts = [torch.linalg.eigh(c) for c in cov.split(max(1, max_batch // 2))]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def bcpr_residual_cfg(img, cfg):
    """BCPR residual with configurable basis step, scaling profile and PCA scope (R1-10).

    cfg keys (missing keys take BCPR_DEFAULT): q (coefficient step and input scaling; default 0.024),
    q_v, quant_v, sigma, sigma_p, and
      basis = "block"  PCA of each k x k block's covariance (the paper),
              "image"  one PCA basis per image (covariance of all its pixels), used for every block,
              "fixed"  one fixed basis (fixed_V, 3x3, columns = components) for all images.
    Block size k=4 and coefficient step q=0.024 are unchanged. With the default cfg this equals
    ResNet.pca_block_round_residual_fast_accel_1stRGB_2ndPCA."""
    c = dict(BCPR_DEFAULT, **cfg)
    k, q = c.get("block", BLOCK_BCPR), c.get("q", Q_BCPR)
    B, C, H, W = img.shape
    x = img.to(torch.float32)
    patches = torch.nn.functional.unfold(x, kernel_size=k, stride=k)
    nb = patches.shape[-1]
    patches = patches.view(B, C, k * k, nb).permute(0, 3, 1, 2).reshape(-1, 3, k * k)
    mu = patches.mean(dim=2, keepdim=True)
    Xc = patches - mu
    if c["basis"] == "block":
        cov = torch.bmm(Xc, Xc.transpose(1, 2)) / (Xc.shape[2] - 1)
    elif c["basis"] == "image":
        xi = x.reshape(B, 3, -1)
        xi = xi - xi.mean(dim=2, keepdim=True)
        cov = (torch.bmm(xi, xi.transpose(1, 2)) / (xi.shape[2] - 1)).repeat_interleave(nb, dim=0)
    if c["basis"] in ("block", "image"):
        eigvals, V = _eigh_bounded(cov)
        idx = torch.argsort(eigvals, dim=1, descending=True)
        V = torch.gather(V, 2, idx.unsqueeze(1).expand(-1, 3, -1))
    else:
        V = torch.as_tensor(c["fixed_V"], dtype=x.dtype, device=x.device).expand(Xc.shape[0], 3, 3)
    if c["quant_v"]:
        V = torch.round(V / c["q_v"]) * c["q_v"]
    Z = torch.bmm(V.transpose(1, 2), Xc)
    s = torch.tensor(c["sigma"], device=Z.device, dtype=Z.dtype).view(1, 3, 1)
    s2 = torch.tensor(c["sigma_p"], device=Z.device, dtype=Z.dtype).view(1, 3, 1)
    Zq = torch.round(Z / s * s2 / q) * q * s / s2
    Xq = torch.bmm(V, Zq) + mu
    Xq = Xq.view(B, nb, 3, k * k).permute(0, 2, 3, 1).reshape(B, 3 * k * k, nb)
    Xq = torch.nn.functional.fold(Xq, (H, W), kernel_size=k, stride=k).to(img.dtype)
    return img - Xq


class SingleBranch(nn.Module):
    def __init__(self, branch, bcpr_cfg=None):
        super().__init__()
        assert branch in BRANCH_MODULES, branch
        self.branch = branch
        self.bcpr_cfg = bcpr_cfg                  # None -> original residual code path
        full = resnet50(num_classes=1)            # same initialisation as the two-branch model
        for name in BRANCH_MODULES[branch]:
            setattr(self, name, getattr(full, name))
        self.relu, self.maxpool, self.avgpool = full.relu, full.maxpool, full.avgpool

    def forward(self, x):
        """Returns [B, 1] logits of this branch (same value as column 0 / 1 of ResNet.forward)."""
        if self.branch == "bcpr":
            if self.bcpr_cfg is None:
                r, _, _ = ResNet.pca_block_round_residual_fast_accel_1stRGB_2ndPCA(None, x, Q_BCPR, block=BLOCK_BCPR)
            else:
                r = bcpr_residual_cfg(x, self.bcpr_cfg)
            h = self.conv1(r * 3.464 / (self.bcpr_cfg or {}).get("q", Q_BCPR))
            h = self.maxpool(self.relu(self.bn1(h)))
            h = self.layer2(self.layer1(h))
            return self.fc1(self.avgpool(h).view(h.size(0), -1))
        r = ResNet.pid_residual_round(None, x, (Q_PID, Q_PID, Q_PID))
        h = self.conv1_2(r * 3.464 / Q_PID)
        h = self.maxpool(self.relu(self.bn1_2(h)))
        h = self.layer2_2(self.layer1_2(h))
        return self.fc1_2(self.avgpool(h).view(h.size(0), -1))


def branch_keys(sd, branch):
    prefixes = tuple(n + "." for n in BRANCH_MODULES[branch])
    return {k: v for k, v in sd.items() if k.startswith(prefixes)}


def read_state_dict(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck) if isinstance(ck, dict) else ck
    return {k.replace("module.", ""): v for k, v in sd.items()}, ck


def load_branch(path, branch, device="cpu"):
    """Load a branch from a single-branch checkpoint (train_branch.py) or from the
    matching half of a two-branch MORD checkpoint."""
    sd, ck = read_state_dict(path)
    m = SingleBranch(branch, bcpr_cfg=ck.get("bcpr_cfg") if isinstance(ck, dict) else None)
    m.load_state_dict(branch_keys(sd, branch), strict=True)
    return m.to(device).eval()
