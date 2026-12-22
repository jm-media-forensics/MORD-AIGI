# -*- coding: utf-8 -*-
"""
Continue an original 40-epoch block-size ablation run (NPR-main2/checkpoints/blockk=2, blockis16)
from its epoch-39 checkpoint to epoch 49, so that it matches the 50-epoch runs of the k table.

Same training as train_progan_bcpr.py (BCPR-only loss, data, Adam, lr x0.9 at the end of every
10th epoch). The BCPR weights and their Adam moments are taken from the original checkpoint
(the original optimizer covers both branches; the BCPR entries are picked by parameter name).
The lr continues the original schedule: 4e-4 * 0.9**3 in epoch 40, then 4e-4 * 0.9**4.
The original checkpoint is only read (copy it next to the output first).

  python resume_lab_bcpr.py --init checkpoints/lab_resume_k2/init_epoch_39.pth --bcpr_block 2 \
      --name lab_resume_k2 --dataroot ~/workspace/NPR-DeepfakeDetection-main2/datasets/ForenSynths_train_val \
      --classes car,cat,chair,horse --batch_size 64 --delr_freq 10 --lr 0.0004 --last_epoch 40 --niter 50 \
      --checkpoints_dir ~/reviewcode/checkpoints
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_progan_bcpr import TrainOptions, create_dataloader, seed_torch  # noqa: E402
from branch_model import SingleBranch, branch_keys  # noqa: E402

BUFFERS = ("running_mean", "running_var", "num_batches_tracked")


def main():
    pa = argparse.ArgumentParser(add_help=False)
    pa.add_argument("--init", required=True)
    pa.add_argument("--bcpr_block", type=int, required=True)
    pa.add_argument("--seed", type=int, default=100)
    mine, rest = pa.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    opt = TrainOptions().parse()
    seed_torch(mine.seed)
    cfg = {"block": mine.bcpr_block}

    opt.dataroot = "{}/{}/".format(opt.dataroot, opt.train_split)
    save_dir = os.path.join(opt.checkpoints_dir, opt.name)
    os.makedirs(save_dir, exist_ok=True)
    log = open(os.path.join(save_dir, "log.txt"), "a")

    def say(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    ck = torch.load(mine.init, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in ck["model"].items()}
    dev = torch.device(f"cuda:{opt.gpu_ids[0]}")
    model = SingleBranch("bcpr", bcpr_cfg=cfg)
    model.load_state_dict(branch_keys(sd, "bcpr"), strict=True)
    model = model.to(dev).train()

    # original optimizer: Adam over all parameters of the two-branch model, in state_dict order
    lab_params = [k for k in sd if not k.endswith(BUFFERS)]
    ost = ck["optimizer"]
    assert len(ost["param_groups"]) == 1 and len(ost["param_groups"][0]["params"]) == len(lab_params), \
        (len(ost["param_groups"][0]["params"]), len(lab_params))
    pos = {name: ost["param_groups"][0]["params"][i] for i, name in enumerate(lab_params)}
    lr0 = opt.lr * 0.9 ** ((opt.last_epoch - 1) // opt.delr_freq)
    optim = torch.optim.Adam(model.parameters(), lr=lr0, betas=(opt.beta1, 0.999))
    for name, p in model.named_parameters():
        s = ost["state"][pos[name]]
        assert s["exp_avg"].shape == p.shape, name
        optim.state[p] = {k: (v.to(dev) if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in s.items()}
    bce = nn.BCEWithLogitsLoss()
    say(f"resume {mine.init} (total_steps {ck.get('total_steps')}): bcpr_cfg={cfg} seed={mine.seed}")
    loader = create_dataloader(opt)
    say(f"images={len(loader.dataset)} batches/epoch={len(loader)} lr={lr0:.4e} epochs={opt.last_epoch}..{opt.niter - 1}")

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
        torch.save({"model": model.state_dict(), "bcpr_cfg": cfg, "epoch": epoch},
                   os.path.join(save_dir, f"model_epoch_{epoch}.pth"))
    torch.save({"model": model.state_dict(), "bcpr_cfg": cfg, "epoch": opt.niter - 1},
               os.path.join(save_dir, "model_last.pth"))
    json.dump({"bcpr_cfg": cfg, "seed": mine.seed, "init": mine.init}, open(os.path.join(save_dir, "done.json"), "w"))
    say("done")


if __name__ == "__main__":
    main()
