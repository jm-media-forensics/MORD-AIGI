# -*- coding: utf-8 -*-
"""
Ablation of the BCPR basis step q_v under the original clean protocol (Table 17 setting):
trains ONLY the BCPR branch on ForenSynths ProGAN (car, cat, chair, horse), exactly like the
paper's UFD model. Evaluate the result on UniversalFakeDetect with
`ufd_ci.py --sets ufd --pid_ckpt <paper ckpt>` and read the BCPR row.

Same as the original training (NPR-main2/train.py, mirrored by ~/MORD-AIGI/main_table_protocol):
  data      main_table_protocol create_dataloader: tile small images, RandomCrop(224) + flip,
            no resize, no normalization, no degradation augmentation
  loss      BCE on the BCPR logit (the original loss is BCE(BCPR) + BCE(PiD); the branches share
            no parameters and there is no gradient clipping, so the BCPR branch is trained
            the same way)
  optim     Adam(lr, betas=(beta1, 0.999)), lr x0.9 at the end of every delr_freq-th epoch
            (epoch != 0), epochs range(last_epoch, niter), seed 100
  output    <checkpoints_dir>/<name>/model_last.pth ({"model", "bcpr_cfg"}), loadable with
            branch_model.load_branch(path, "bcpr")

  python train_progan_bcpr.py --bcpr_qv 0.005 --name progan_bcpr_qv0005 \
      --dataroot ~/workspace/NPR-DeepfakeDetection-main2/datasets/ForenSynths_train_val \
      --classes car,cat,chair,horse --batch_size 64 --delr_freq 10 --lr 0.0004 --niter 50 \
      --checkpoints_dir ~/reviewcode/checkpoints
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

HERE = os.path.dirname(os.path.abspath(__file__))
MT = os.path.join(os.path.expanduser(os.environ.get("MORD_REPO", "~/MORD-AIGI")), "main_table_protocol")
sys.path.insert(0, MT)
from options.train_options import TrainOptions  # noqa: E402  (main_table_protocol)
from data import create_dataloader  # noqa: E402
sys.path.insert(0, HERE)
from branch_model import SingleBranch  # noqa: E402


def seed_torch(seed=100):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    pa = argparse.ArgumentParser(add_help=False)
    pa.add_argument("--bcpr_qv", type=float, default=None)
    pa.add_argument("--bcpr_no_quant_v", action="store_true")
    pa.add_argument("--bcpr_block", type=int, default=None)
    pa.add_argument("--bcpr_no_quant_coef", action="store_true")
    pa.add_argument("--bcpr_no_rescale", action="store_true")
    pa.add_argument("--seed", type=int, default=100)
    mine, rest = pa.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    opt = TrainOptions().parse()
    seed_torch(mine.seed)

    cfg = {}
    if mine.bcpr_qv is not None:
        cfg["q_v"] = mine.bcpr_qv
    if mine.bcpr_no_quant_v:
        cfg["quant_v"] = False
    if mine.bcpr_block is not None:
        cfg["block"] = mine.bcpr_block
    if mine.bcpr_no_quant_coef:
        cfg["quant_coef"] = False
    if mine.bcpr_no_rescale:
        cfg["rescale"] = False
    cfg = cfg or None

    opt.dataroot = "{}/{}/".format(opt.dataroot, opt.train_split)
    save_dir = os.path.join(opt.checkpoints_dir, opt.name)
    os.makedirs(save_dir, exist_ok=True)
    log = open(os.path.join(save_dir, "log.txt"), "a")

    def say(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    loader = create_dataloader(opt)
    dev = torch.device(f"cuda:{opt.gpu_ids[0]}")
    model = SingleBranch("bcpr", bcpr_cfg=cfg).to(dev).train()
    optim = torch.optim.Adam(model.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()
    say(f"BCPR-only ProGAN training: bcpr_cfg={cfg} seed={mine.seed} images={len(loader.dataset)} "
        f"batches/epoch={len(loader)} lr={opt.lr} epochs={opt.last_epoch}..{opt.niter - 1}")

    for epoch in range(opt.last_epoch, opt.niter):
        t0, losses = time.time(), []
        for x, y in loader:
            x, y = x.to(dev), y.to(dev).float()
            loss = bce(model(x)[:, 0], y)
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(loss.item())
        if epoch % opt.delr_freq == 0 and epoch != 0:
            for g in optim.param_groups:
                g["lr"] *= 0.9
        say(f"epoch {epoch:3d} loss {np.mean(losses):.4f} lr {optim.param_groups[0]['lr']:.2e} {time.time() - t0:.0f}s")
        if epoch % 10 == 9:
            torch.save({"model": model.state_dict(), "bcpr_cfg": cfg, "epoch": epoch},
                       os.path.join(save_dir, f"model_epoch_{epoch}.pth"))
    torch.save({"model": model.state_dict(), "bcpr_cfg": cfg, "epoch": opt.niter - 1},
               os.path.join(save_dir, "model_last.pth"))
    json.dump({"bcpr_cfg": cfg, "seed": mine.seed}, open(os.path.join(save_dir, "done.json"), "w"))
    say("done")


if __name__ == "__main__":
    main()
