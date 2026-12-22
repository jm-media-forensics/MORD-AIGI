# -*- coding: utf-8 -*-
"""
Does running the BCPR and PiD branches together make MORD faster? (follow-up to latency.py)

Inference variants of MORD (both branches, same weights):
  sequential      the two branches one after the other (as timed in latency.py / the paper)
  streams         the two branches on two CUDA streams
  grouped         both truncated ResNets merged into one network with groups=2 convolutions
  sequential+fp16 / grouped+fp16
                  the CNN part under fp16 autocast; both residuals stay in fp32

First checks on real GenImage test images that every variant reproduces the sequential
logits (fp32 variants) or how many MORD decisions change (fp16 variants), then times all
variants at batch 1 and 64 on random 256x256 inputs, as latency.py does.

  python fused_latency.py --ckpt ~/workspace/FPCA/checkpoints/cfpr_sdv4_paired_mild/model_epoch_last.pth
"""
import argparse
import os
import random
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from branch_model import MORD, Q_BCPR, BLOCK_BCPR, Q_PID, load_branch  # noqa: E402
from networks.resnet import ResNet  # noqa: E402
from eval_mord_all import LabeledDataset  # noqa: E402

TEST_ROOT = "/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test"


# ── residuals (fp32, unchanged code path) and the CNN part of a branch ────────────────────
def residuals(x):
    rb, _, _ = ResNet.pca_block_round_residual_fast_accel_1stRGB_2ndPCA(None, x, Q_BCPR, block=BLOCK_BCPR)
    rp = ResNet.pid_residual_round(None, x, (Q_PID, Q_PID, Q_PID))
    return rb * 3.464 / Q_BCPR, rp * 3.464 / Q_PID


def branch_cnn(m, r):
    """SingleBranch.forward after the residual and the input scaling."""
    if m.branch == "bcpr":
        conv, bn, l1, l2, fc = m.conv1, m.bn1, m.layer1, m.layer2, m.fc1
    else:
        conv, bn, l1, l2, fc = m.conv1_2, m.bn1_2, m.layer1_2, m.layer2_2, m.fc1_2
    h = m.maxpool(m.relu(bn(conv(r))))
    h = l2(l1(h))
    return fc(m.avgpool(h).view(h.size(0), -1))


# ── both branches merged into one network (groups=2) ──────────────────────────────────────
def cat_conv(a, b):
    assert a.bias is None and b.bias is None and a.groups == 1 and a.weight.shape == b.weight.shape
    c = nn.Conv2d(a.in_channels * 2, a.out_channels * 2, a.kernel_size, a.stride, a.padding,
                  groups=2, bias=False)
    c.weight.data = torch.cat([a.weight.data, b.weight.data], 0)
    return c


def cat_bn(a, b):
    n = nn.BatchNorm2d(a.num_features * 2, eps=a.eps)
    for k in ("weight", "bias", "running_mean", "running_var"):
        getattr(n, k).data = torch.cat([getattr(a, k).data, getattr(b, k).data])
    return n


class GroupedBottleneck(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.conv1, self.bn1 = cat_conv(a.conv1, b.conv1), cat_bn(a.bn1, b.bn1)
        self.conv2, self.bn2 = cat_conv(a.conv2, b.conv2), cat_bn(a.bn2, b.bn2)
        self.conv3, self.bn3 = cat_conv(a.conv3, b.conv3), cat_bn(a.bn3, b.bn3)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if a.downsample is not None:
            assert len(a.downsample) == 2
            self.downsample = nn.Sequential(cat_conv(a.downsample[0], b.downsample[0]),
                                            cat_bn(a.downsample[1], b.downsample[1]))

    def forward(self, x):                          # same as Bottleneck.forward
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class GroupedMORD(nn.Module):
    """BCPR channels first, PiD channels second in every layer; outputs [B, 2] branch logits."""

    def __init__(self, b, p):
        super().__init__()
        self.conv1, self.bn1 = cat_conv(b.conv1, p.conv1_2), cat_bn(b.bn1, p.bn1_2)
        self.layer1 = nn.Sequential(*[GroupedBottleneck(u, v) for u, v in zip(b.layer1, p.layer1_2)])
        self.layer2 = nn.Sequential(*[GroupedBottleneck(u, v) for u, v in zip(b.layer2, p.layer2_2)])
        self.relu, self.maxpool, self.avgpool = b.relu, b.maxpool, b.avgpool
        self.fc_b, self.fc_p = b.fc1, p.fc1_2
        self.half = b.fc1.in_features

    def cnn(self, rb, rp):
        h = self.maxpool(self.relu(self.bn1(self.conv1(torch.cat([rb, rp], 1)))))
        h = self.avgpool(self.layer2(self.layer1(h))).flatten(1)
        return torch.cat([self.fc_b(h[:, :self.half]), self.fc_p(h[:, self.half:])], 1)


def build_variants(b, p, g):
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()

    def sequential(x):
        return torch.cat([b(x), p(x)], 1)

    def streams(x):
        cur = torch.cuda.current_stream()
        s1.wait_stream(cur)
        s2.wait_stream(cur)
        with torch.cuda.stream(s1):
            ob = b(x)
        with torch.cuda.stream(s2):
            op = p(x)
        cur.wait_stream(s1)
        cur.wait_stream(s2)
        return torch.cat([ob, op], 1)

    def grouped(x):
        return g.cnn(*residuals(x))

    def sequential_fp16(x):
        rb, rp = residuals(x)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            o = torch.cat([branch_cnn(b, rb), branch_cnn(p, rp)], 1)
        return o.float()

    def grouped_fp16(x):
        rb, rp = residuals(x)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            o = g.cnn(rb, rp)
        return o.float()

    return {"sequential": sequential, "streams": streams, "grouped": grouped,
            "sequential+fp16": sequential_fp16, "grouped+fp16": grouped_fp16}


def mord_prob(o):
    return torch.sigmoid(o).mean(1)                # probability averaging of the two branches


def check(variants, n, bs, workers, dev):
    full = sorted(LabeledDataset(TEST_ROOT).samples)
    samples = random.Random(0).sample(full, min(n, len(full)))
    ld = DataLoader(LabeledDataset(TEST_ROOT, samples=samples), batch_size=bs,
                    num_workers=workers, shuffle=False)
    outs = {k: [] for k in variants}
    labels = []
    with torch.no_grad():
        for x, y in ld:
            x = x.to(dev, non_blocking=True)
            for k, fn in variants.items():
                outs[k].append(fn(x).float().cpu())
            labels.append(y)
    y = torch.cat(labels).numpy()
    ref = torch.cat(outs["sequential"])
    lines = [f"Check on {len(y)} random GenImage test images (8 generators, seed 0); "
             "reference = sequential fp32.", "",
             "| variant | max abs logit diff | MORD decisions changed | MORD AP (%) | MORD Acc (%) |",
             "|---|---:|---:|---:|---:|"]
    for k in variants:
        o = torch.cat(outs[k])
        pr = mord_prob(o).numpy()
        flips = int(((pr > 0.5) != (mord_prob(ref).numpy() > 0.5)).sum())
        lines.append(f"| {k} | {(o - ref).abs().max().item():.2e} | {flips} | "
                     f"{100 * average_precision_score(y, pr):.2f} | {100 * np.mean((pr > 0.5) == y):.2f} |")
    return lines


def timeit(fn, x, warm, reps, rounds):
    res = []
    with torch.no_grad():
        for _ in range(warm):
            fn(x)
        for _ in range(rounds):
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(reps):
                fn(x)
            torch.cuda.synchronize()
            res.append((time.perf_counter() - t) / reps)
    return statistics.median(res)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--ckpt", default="~/workspace/FPCA/checkpoints/cfpr_sdv4_paired_mild/model_epoch_last.pth")
    pa.add_argument("--n_check", type=int, default=2000)
    pa.add_argument("--num_workers", type=int, default=8)
    pa.add_argument("--out", default="results/fused_latency.md")
    a = pa.parse_args()
    dev = torch.device("cuda")
    ck = os.path.expanduser(a.ckpt)
    b, p = load_branch(ck, "bcpr", dev), load_branch(ck, "pid", dev)
    g = GroupedMORD(b, p).to(dev).eval()
    variants = build_variants(b, p, g)

    lines = [f"# MORD inference variants. GPU: {torch.cuda.get_device_name(0)}; checkpoint: {a.ckpt}", ""]
    lines += check(variants, a.n_check, 64, a.num_workers, dev)
    print("\n".join(lines), flush=True)

    lines += ["", "Timing on random 256x256 inputs (median of 5 rounds x 30 runs).", "",
              "| batch | variant | ms / batch | ms / image | speed-up vs sequential |", "|---:|---|---:|---:|---:|"]
    for bs in (1, 64):
        x = torch.rand(bs, 3, 256, 256, device=dev)
        base = None
        for k, fn in variants.items():
            s = timeit(fn, x, warm=5, reps=30, rounds=5)
            base = base or s
            lines.append(f"| {bs} | {k} | {s * 1000:.2f} | {s * 1000 / bs:.3f} | {base / s:.2f}x |")
            print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
