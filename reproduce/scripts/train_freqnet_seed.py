# -*- coding: utf-8 -*-
"""
R1-7: train FreqNet under exactly the matched protocol used for NPR
(~/MORD-AIGI/NPR/train_npr_paired.py): same paired clean/augmented dataset class, augmentation
presets, loss (BCE(clean) + BCE(aug)), Adam(lr, 0.9, 0.999) without decay, epochs, validation and
checkpoint names. The network is FreqNet (freqnet_model.FreqNetNorm, official code).

Only difference: FreqNet's full-resolution FFT layers do not fit a 12 GB GPU at 32 paired images
(64 views) per step, so each mini-batch of --batch_size images is processed in --accum equal
chunks whose gradients are accumulated before one optimizer step (same effective batch; BatchNorm
statistics are computed per chunk).

  python train_freqnet_seed.py --seed 1 --name freqnet_encv1agg_s1 --dataroot /mnt/data/reviewcode_data/encctrl/v1/ \
      --classes stable_diffusion_v_1_4 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive \
      --checkpoints_dir ~/reviewcode/checkpoints --accum 2
"""
import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NPR_DIR = os.path.join(os.path.expanduser(os.environ.get("MORD_REPO", "~/MORD-AIGI")), "NPR")
sys.path.insert(0, NPR_DIR)

from freqnet_model import FreqNetNorm  # noqa: E402
import train_npr_paired as npr  # noqa: E402


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--accum", type=int, default=2)
    pa.add_argument("--name", required=True)
    pa.add_argument("--dataroot", required=True)
    pa.add_argument("--classes", default="stable_diffusion_v_1_4")
    pa.add_argument("--train_split", default="train")
    pa.add_argument("--val_split", default="val")
    pa.add_argument("--batch_size", type=int, default=32)          # train_npr_paired.py default
    pa.add_argument("--lr", type=float, default=0.0004)
    pa.add_argument("--niter", type=int, default=50)
    pa.add_argument("--cropSize", type=int, default=224)
    pa.add_argument("--aug_preset", default="mild", choices=list(npr.PRESETS))
    pa.add_argument("--checkpoints_dir", default="./checkpoints")
    pa.add_argument("--num_workers", type=int, default=4)
    pa.add_argument("--save_freq", type=int, default=5)
    pa.add_argument("--resume", action="store_true",
                    help="continue from <name>/resume.pth (model + Adam state + epoch), written after every epoch")
    opt = pa.parse_args()
    assert opt.batch_size % opt.accum == 0

    npr.seed_all(opt.seed)
    device = torch.device("cuda")
    out_dir = os.path.join(opt.checkpoints_dir, opt.name)
    os.makedirs(out_dir, exist_ok=True)
    train_root = os.path.join(opt.dataroot, opt.train_split, opt.classes)
    val_root = os.path.join(opt.dataroot, opt.val_split, opt.classes)
    print(f"[train_freqnet_seed] FreqNet (official), seed {opt.seed}, batch {opt.batch_size} = "
          f"{opt.accum} x {opt.batch_size // opt.accum}, aug {opt.aug_preset} -> {npr.PRESETS[opt.aug_preset]}", flush=True)

    train_ds = npr.PairedNPRDataset(train_root, crop=opt.cropSize, augmentor=npr.RobustAugment(npr.PRESETS[opt.aug_preset]))
    train_loader = DataLoader(train_ds, batch_size=opt.batch_size, shuffle=True, num_workers=opt.num_workers,
                              pin_memory=True, drop_last=True)
    val_ds = npr.ValNPRDataset(val_root)
    val_loader = DataLoader(val_ds, batch_size=opt.batch_size, shuffle=False, num_workers=opt.num_workers)
    print(f"Train(paired): {len(train_ds)}  Val: {len(val_ds)}", flush=True)

    model = FreqNetNorm().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999))
    best_acc, start = 0.0, 0
    resume_path = os.path.join(out_dir, "resume.pth")
    if opt.resume and os.path.isfile(resume_path):
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); optimizer.load_state_dict(st["optim"])
        best_acc, start = st["best_acc"], st["epoch"] + 1
        torch.set_rng_state(st["torch_rng"]); torch.cuda.set_rng_state(st["cuda_rng"])
        npr.random.setstate(st["py_rng"]); npr.np.random.set_state(st["np_rng"])
        print(f"resumed from epoch {st['epoch']} (best val acc {best_acc * 100:.2f})", flush=True)
    for epoch in range(start, opt.niter):
        model.train()
        t0, running, nb = time.time(), 0.0, 0
        for clean, aug, labels in train_loader:
            optimizer.zero_grad()
            labels = labels.float().view(-1, 1)
            total = 0.0
            for c, a, l in zip(clean.chunk(opt.accum), aug.chunk(opt.accum), labels.chunk(opt.accum)):
                c, a, l = c.to(device), a.to(device), l.to(device)
                loss = (criterion(model(c), l) + criterion(model(a), l)) / opt.accum
                loss.backward()
                total += loss.item()
            optimizer.step()
            running += total; nb += 1
        msg = f"[epoch {epoch:2d}] loss={running / max(nb, 1):.4f} ({time.time() - t0:.0f}s)"
        if epoch % opt.save_freq == 0 or epoch == opt.niter - 1:
            acc, ap = npr.validate(model, val_loader, device)
            msg += f" | val acc={acc * 100:.2f} ap={ap * 100:.2f}"
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), os.path.join(out_dir, "model_best.pth"))
            torch.save(model.state_dict(), os.path.join(out_dir, f"model_epoch_{epoch}.pth"))
        print(msg, flush=True)
        torch.save(model.state_dict(), os.path.join(out_dir, "model_epoch_last.pth"))
        torch.save({"model": model.state_dict(), "optim": optimizer.state_dict(), "epoch": epoch,
                    "best_acc": best_acc, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "py_rng": npr.random.getstate(), "np_rng": npr.np.random.get_state()}, resume_path)
    print(f"Done. best val acc={best_acc * 100:.2f}. checkpoints in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
