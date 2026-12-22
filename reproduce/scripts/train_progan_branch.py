"""Train one clean ProGAN branch for the UFD and Self-Synthesis tables.

The data, optimizer, and epoch loop follow the original main_table_protocol
training code. BCPR and PiD are trained in separate processes with separate
optimizer states. No UFD or Self-Synthesis test image is used during training.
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
MORD = os.path.expanduser(os.environ.get("MORD_REPO", "~/MORD-AIGI"))
sys.path.insert(0, os.path.join(MORD, "main_table_protocol"))
from options.train_options import TrainOptions  # noqa: E402
from data import create_dataloader  # noqa: E402
sys.path.insert(0, HERE)
from branch_model import SingleBranch  # noqa: E402


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--branch", choices=("bcpr", "pid"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    opt = TrainOptions().parse()

    random.seed(args.seed)
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False

    opt.dataroot = os.path.join(opt.dataroot, opt.train_split)
    save_dir = os.path.join(opt.checkpoints_dir, opt.name)
    os.makedirs(save_dir, exist_ok=True)
    loader = create_dataloader(opt)
    device = torch.device(f"cuda:{opt.gpu_ids[0]}" if opt.gpu_ids else "cpu")
    model = SingleBranch(args.branch).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()

    with open(os.path.join(save_dir, "log.txt"), "a", encoding="utf-8") as log:
        def say(message):
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        say(f"branch={args.branch} seed={args.seed} images={len(loader.dataset)} "
            f"batches/epoch={len(loader)} epoch_range={opt.last_epoch}..{opt.niter - 1}")
        for epoch in range(opt.last_epoch, opt.niter):
            start = time.time()
            losses = []
            for x, y in loader:
                x, y = x.to(device), y.to(device).float()
                loss = bce(model(x)[:, 0], y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            if epoch % opt.delr_freq == 0 and epoch != 0:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.9
            say(f"epoch={epoch} loss={np.mean(losses):.5f} "
                f"lr={optimizer.param_groups[0]['lr']:.6g} seconds={time.time() - start:.0f}")

        checkpoint = os.path.join(save_dir, "model_last.pth")
        torch.save({"model": model.state_dict(), "branch": args.branch,
                    "seed": args.seed, "epoch": opt.niter - 1}, checkpoint)
        with open(os.path.join(save_dir, "done.json"), "w", encoding="utf-8") as f:
            json.dump({"branch": args.branch, "seed": args.seed,
                       "epoch_range": [opt.last_epoch, opt.niter - 1],
                       "train_images": len(loader.dataset)}, f)
        say(f"saved {checkpoint}")


if __name__ == "__main__":
    main()
