# -*- coding: utf-8 -*-
"""
R1-7 / minor 9: cost of the residual construction itself and end-to-end throughput.

Measures, on 256x256 inputs, (a) the BCPR residual (block PCA, eigendecomposition,
quantization, reconstruction) and the PiD residual alone, and (b) full forward passes of
BCPR, PiD, MORD (both branches) and NPR, at batch 1 and batch 64, on GPU and on CPU.
"""
import argparse
import importlib.util
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from branch_model import SingleBranch, MORD, Q_BCPR, BLOCK_BCPR, Q_PID  # noqa: E402
from networks.resnet import ResNet  # noqa: E402


def npr_model():
    spec = importlib.util.spec_from_file_location("npr_resnet", os.path.join(MORD, "NPR", "networks", "resnet.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.resnet50(num_classes=1)


def timeit(fn, x, dev, reps):
    with torch.no_grad():
        for _ in range(3):
            fn(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            fn(x)
        if dev == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def univfd_model(path, dev):
    from dump_logits import load_detector
    return load_detector("univfd", path, dev).float().eval()


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--out", default="results/latency.md")
    pa.add_argument("--univfd", default=None, help="UnivFD fc checkpoint; adds UnivFD (CLIP ViT-L/14, 224x224 input)")
    a = pa.parse_args()
    devs = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-"
    lines = [f"# Latency (256x256 input; UnivFD 224x224). GPU: {name}; CPU threads: {torch.get_num_threads()}", ""]
    if a.univfd:
        nparams = lambda m: sum(t.numel() for t in m.parameters())
        b, p, n, u = SingleBranch("bcpr"), SingleBranch("pid"), npr_model(), univfd_model(os.path.expanduser(a.univfd), "cpu")
        lines += ["| model | parameters (M) |", "|---|---:|",
                  f"| BCPR branch | {nparams(b)/1e6:.3f} |", f"| PiD branch | {nparams(p)/1e6:.3f} |",
                  f"| MORD (both branches) | {(nparams(b)+nparams(p))/1e6:.3f} |", f"| NPR | {nparams(n)/1e6:.3f} |",
                  f"| UnivFD (CLIP ViT-L/14 + linear) | {nparams(u)/1e6:.3f} |", ""]
        print("\n".join(lines), flush=True)
    lines += ["| device | batch | operation | ms / batch | ms / image | images / s |", "|---|---:|---|---:|---:|---:|"]
    for dev in devs:
        b, p, n = SingleBranch("bcpr").to(dev).eval(), SingleBranch("pid").to(dev).eval(), npr_model().to(dev).eval()
        u = univfd_model(os.path.expanduser(a.univfd), dev) if a.univfd else None
        ops = {
            "BCPR residual only": lambda x: ResNet.pca_block_round_residual_fast_accel_1stRGB_2ndPCA(None, x, Q_BCPR, block=BLOCK_BCPR),
            "PiD residual only": lambda x: ResNet.pid_residual_round(None, x, (Q_PID,) * 3),
            "BCPR branch (residual + CNN)": b,
            "PiD branch (residual + CNN)": p,
            "MORD (both branches)": lambda x: (b(x), p(x)),
            "NPR": n,
        }
        for bs in (1, 64) if dev == "cuda" else (1, 16):
            x = torch.rand(bs, 3, 256, 256, device=dev)
            run = dict(ops)
            if u is not None:
                xu = torch.rand(bs, 3, 224, 224, device=dev)
                run["UnivFD fp32"] = lambda _x: u(xu)
                if dev == "cuda":
                    def u16(_x):
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            return u(xu)
                    run["UnivFD fp16 autocast (as evaluated)"] = u16
            for op, fn in run.items():
                s = timeit(fn, x, dev, reps=20 if dev == "cuda" else 5)
                lines.append(f"| {dev} | {bs} | {op} | {s*1000:.2f} | {s*1000/bs:.3f} | {bs/s:.1f} |")
                print(lines[-1], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
