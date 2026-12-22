# -*- coding: utf-8 -*-
"""
Train ONE MORD branch (BCPR or PiD) on its own, with its own seed and checkpoint.

Same data pipeline, augmentation, loss and schedule as ~/MORD-AIGI/train_robust_paired.py
(imported, not modified); the only difference is that the model contains a single branch,
so the branch has its own optimizer state and gradient clipping instead of sharing them
with the other branch.

  data      paired loader: every image gives a clean view and a mild-augmented view
            (JPEG QF 70-100 p=0.3, blur sigma 0-1 p=0.3), synchronized crop 224 + flip
  loss      BCE(clean) + aug_weight * [BCE(aug | real) + BCE(aug | fake)]   (aug_weight 0.5)
  optim     Adam(lr, betas=(beta1, 0.999)), no weight decay, grad-norm clip 1.0,
            lr x0.9 at the end of every delr_freq-th epoch
  epochs    range(last_epoch, niter) exactly as the original loop (default -1..niter-1)
  selection none: the final weights are used (model_last.pth); snapshots every 10 epochs
  --no_resize  drop the Resize(256,256): crops are taken at native resolution

  cd ~/reviewcode
  python train_branch.py --branch pid --seed 1 --name pid_s1 \
      --dataroot ~/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out/ \
      --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 \
      --cropSize 224 --aug_preset mild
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

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from branch_model import SingleBranch, MORD  # noqa: E402  (puts ~/MORD-AIGI on sys.path)

import train_robust_paired as trp  # noqa: E402
from data.datasets_paired import create_paired_dataloader  # noqa: E402
from data.robust_augment import build_augmentor  # noqa: E402
from eval_mord_all import LabeledDataset, translate_duplicate  # noqa: E402
import torchvision.transforms as T  # noqa: E402

DEFAULT_VAL = "/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/val/stable_diffusion_v_1_4"


@torch.no_grad()
def val_acc(model, loader, dev):
    model.eval()
    ok = n = 0
    for x, y in loader:
        p = model(x.to(dev))[:, 0].cpu() > 0
        ok += (p.long() == y).sum().item()
        n += len(y)
    model.train()
    return ok / max(n, 1)


def main():
    pa = argparse.ArgumentParser(add_help=False)
    pa.add_argument("--branch", choices=["bcpr", "pid"], required=True)
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--val_dir", default=DEFAULT_VAL, help="logged only, never used for selection")
    pa.add_argument("--save_every", type=int, default=10)
    pa.add_argument("--disable_noise_aug", action="store_true",
                    help="only remove additive noise from the existing augmentation preset")
    pa.add_argument("--stop_after_epoch", type=int, default=None,
                    help="stop cleanly after saving this epoch (for validation or planned pauses)")
    pa.add_argument("--no_resize", action="store_true",
                    help="skip the Resize(256,256) of the original pipeline: random crops are taken "
                         "at native resolution (small images are still tiled), validation uses a "
                         "native-resolution center crop")
    g = pa.add_argument_group("BCPR variants (R1-10); default = paper setting, original code path")
    g.add_argument("--bcpr_qv", type=float, default=None, help="basis quantization step q_v")
    g.add_argument("--bcpr_q", type=float, default=None)
    g.add_argument("--bcpr_block", type=int, default=None)
    g.add_argument("--bcpr_no_quant_v", action="store_true", help="do not quantize the basis")
    g.add_argument("--bcpr_sigma_p", type=float, nargs=3, default=None, help="re-scaling vector sigma'")
    g.add_argument("--bcpr_basis", choices=["block", "image", "fixed"], default=None,
                   help="PCA scope: per block (paper), per image, or one fixed basis")
    g.add_argument("--bcpr_fixed_V", default=None, help="JSON file with the 3x3 fixed basis (columns)")
    mine, rest = pa.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    bcpr_cfg = {}
    if mine.bcpr_q is not None:
        bcpr_cfg['q'] = mine.bcpr_q
    if mine.bcpr_block is not None:
        bcpr_cfg['block'] = mine.bcpr_block
    if mine.bcpr_qv is not None:
        bcpr_cfg["q_v"] = mine.bcpr_qv
    if mine.bcpr_no_quant_v:
        bcpr_cfg["quant_v"] = False
    if mine.bcpr_sigma_p is not None:
        bcpr_cfg["sigma_p"] = tuple(mine.bcpr_sigma_p)
    if mine.bcpr_basis is not None:
        bcpr_cfg["basis"] = mine.bcpr_basis
    if mine.bcpr_fixed_V is not None:
        bcpr_cfg["fixed_V"] = json.load(open(mine.bcpr_fixed_V))
    bcpr_cfg = bcpr_cfg or None
    opt = trp.PairedTrainOptions().parse()           # same options as the original script
    trp.seed_torch(mine.seed)

    dev = torch.device(f"cuda:{opt.gpu_ids[0]}" if opt.gpu_ids else "cpu")
    save_dir = os.path.join(opt.checkpoints_dir, opt.name)
    os.makedirs(save_dir, exist_ok=True)
    log = open(os.path.join(save_dir, "log.txt"), "a")

    def say(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    say("cmd: " + " ".join([os.path.basename(__file__), f"--branch {mine.branch}", f"--seed {mine.seed}"] + rest))
    opt.dataroot = f"{opt.dataroot}/{opt.train_split}/"
    overrides = {}
    if mine.disable_noise_aug:
        overrides['noise_prob'] = 0.0
    if opt.aug_jpg_qual is not None:
        overrides["jpg_qual_range"] = tuple(opt.aug_jpg_qual)
    if opt.aug_blur_sig is not None:
        overrides["blur_sig_range"] = tuple(opt.aug_blur_sig)
    if opt.aug_resize_prob is not None:
        overrides["resize_prob"] = opt.aug_resize_prob
    augmentor = build_augmentor(opt.aug_preset, **overrides)
    loader = create_paired_dataloader(opt, augmentor)
    if mine.no_resize:
        dsets = getattr(loader.dataset, "datasets", [loader.dataset])
        for d in dsets:                                  # PairedImageFolder.resize -> identity
            d.resize = lambda im: im
    say(f"branch={mine.branch} seed={mine.seed} augmentor={augmentor} no_resize={mine.no_resize} "
        f"train images={len(loader.dataset)} batches/epoch={len(loader)}")

    val_loader = None
    if mine.val_dir and os.path.isdir(mine.val_dir):
        vds = LabeledDataset(mine.val_dir, "clean", crop=256)
        if mine.no_resize:
            vds.tf = T.Compose([T.Lambda(lambda im: translate_duplicate(im, 256)),
                                T.CenterCrop(256), T.ToTensor()])
        val_loader = torch.utils.data.DataLoader(vds, batch_size=128, num_workers=4)

    model = SingleBranch(mine.branch, bcpr_cfg=bcpr_cfg).to(dev)
    model.train()
    if bcpr_cfg is not None:
        say(f"bcpr_cfg={bcpr_cfg}")
    optim = torch.optim.Adam(model.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()
    w_real = opt.aug_weight if opt.aug_weight_real is None else opt.aug_weight_real
    w_fake = opt.aug_weight if opt.aug_weight_fake is None else opt.aug_weight_fake
    say(f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M lr={opt.lr} "
        f"aug_weight real/fake={w_real}/{w_fake} epochs={opt.last_epoch}..{opt.niter - 1}")

    resume_path = os.path.join(save_dir, "train_state_last.pth")
    config = {"branch": mine.branch, "seed": mine.seed,
              "dataroot": opt.dataroot, "classes": opt.classes,
              "batch_size": opt.batch_size, "lr": opt.lr, "niter": opt.niter,
              "cropSize": opt.cropSize, "aug_preset": opt.aug_preset,
              "aug_weight_real": w_real, "aug_weight_fake": w_fake,
              "no_resize": mine.no_resize, "bcpr_cfg": bcpr_cfg}
    # Preserve existing checkpoints' config schema when no new override is used.
    if mine.disable_noise_aug:
        config['disable_noise_aug'] = True
    if opt.name.startswith(('r2_noiseoff_', 'r2_dev_', 'r2_devsel_')):
        config['num_threads'] = opt.num_threads
        config['augmentation_config'] = vars(augmentor)
    step = 0
    start_epoch = opt.last_epoch
    if os.path.isfile(resume_path):
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ck.get("config") != config:
            raise ValueError("Saved training configuration differs from this run")
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        step = ck["steps"]
        start_epoch = ck["epoch"] + 1
        random.setstate(ck["rng_python"])
        np.random.set_state(ck["rng_numpy"])
        torch.set_rng_state(ck["rng_torch"])
        if torch.cuda.is_available() and ck["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        say(f"resumed from completed epoch {ck['epoch']} step {step}")

    def save_training_state(epoch):
        state = {"version": 1, "config": config, "epoch": epoch,
                 "steps": step, "model": model.state_dict(),
                 "optimizer": optim.state_dict(),
                 "rng_python": random.getstate(),
                 "rng_numpy": np.random.get_state(),
                 "rng_torch": torch.get_rng_state(),
                 "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        temporary = resume_path + f".tmp.{os.getpid()}"
        torch.save(state, temporary)
        os.replace(temporary, resume_path)

    def save(tag, epoch):
        torch.save({"model": model.state_dict(), "branch": mine.branch, "seed": mine.seed,
                    "epoch": epoch, "args": vars(opt), "bcpr_cfg": bcpr_cfg},
                   os.path.join(save_dir, f"model_{tag}.pth"))

    for epoch in range(start_epoch, opt.niter):
        t0, losses = time.time(), []
        for x_clean, x_aug, y in loader:
            x_clean = x_clean.to(dev)
            y = y.to(dev).float()
            real, fake = y < 0.5, y >= 0.5
            optim.zero_grad()
            loss = bce(model(x_clean)[:, 0], y)
            # A zero augmentation weight must mean no augmented forward pass:
            # even with zero loss, that pass would otherwise update BatchNorm.
            if w_real > 0 or w_fake > 0:
                out_aug = model(x_aug.to(dev))[:, 0]
                if real.any() and w_real > 0:
                    loss = loss + w_real * bce(out_aug[real], y[real])
                if fake.any() and w_fake > 0:
                    loss = loss + w_fake * bce(out_aug[fake], y[fake])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim.step()
            losses.append(loss.item())
            step += 1
        if epoch % opt.delr_freq == 0 and epoch != 0:
            for g in optim.param_groups:
                g["lr"] *= 0.9
        msg = f"epoch {epoch:3d} loss {np.mean(losses):.4f} lr {optim.param_groups[0]['lr']:.2e} {time.time()-t0:.0f}s"
        if val_loader is not None and (epoch % 5 == 4 or epoch == opt.niter - 1):
            msg += f" val_acc {val_acc(model, val_loader, dev)*100:.2f}"
        say(msg)
        if mine.save_every and epoch >= 0 and epoch % mine.save_every == mine.save_every - 1:
            save(f"epoch_{epoch}", epoch)
        save_training_state(epoch)
        if mine.stop_after_epoch is not None and epoch >= mine.stop_after_epoch:
            say(f"stopped after epoch {epoch} with resumable state saved")
            return
    save("last", opt.niter - 1)
    json.dump({"branch": mine.branch, "seed": mine.seed, "steps": step}, open(os.path.join(save_dir, "done.json"), "w"))
    say(f"saved {os.path.join(save_dir, 'model_last.pth')}")


if __name__ == "__main__":
    main()
