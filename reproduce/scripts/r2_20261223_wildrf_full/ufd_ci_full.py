# -*- coding: utf-8 -*-
"""
Tables 1-3 (UniversalFakeDetect, Self-Synthesis) for one two-branch checkpoint, with
95% stratified-bootstrap confidence intervals (R1-3) and an optional encoding check of
the UFD diffusion subsets (R1-6).

Test preprocessing = main_table_protocol: tile-if-small -> CenterCrop(256) -> ToTensor,
no resize, no normalization (UFD, Self-Synthesis, GenImage Table 4); WildRF uses its own
table protocol (whole image resized to 256x256). mAcc / mAP = unweighted mean over
subsets (generators or platforms), as in the paper.
Sets: ufd, selfsyn, genimage (Table 4), wildrf (WildRF table). Bootstrap: resample images with replacement inside every (subset, class)
stratum; paired CIs for MORD - PiD and MORD - BCPR use the same resamples.

--v1_diffusion: in the DiffusionForensics subsets real images are JPEG (QF 95/96) and
generated images PNG. With this flag every generated image is first saved as JPEG with
the quantization tables and chroma subsampling of a real image of the same subset
(deterministic pairing), as in the GenImage V1 control; real images are untouched.

  python ufd_ci.py --ckpt .../model_mord_merged.pth --tag merged --out_dir results/ufd_ci
"""
import argparse
import io
import json
import os
import sys
import zlib

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageFile, JpegImagePlugin
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from branch_model import load_branch  # noqa: E402
from eval_mord_all import translate_duplicate  # noqa: E402  (MORD-AIGI on sys.path via branch_model)

GT = os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/datasets/Generalization_Test")
UFD = [("ProGAN", "ForenSynths_test/progan"), ("CycleGAN", "ForenSynths_test/cyclegan"),
       ("BigGAN", "ForenSynths_test/biggan"), ("StyleGAN", "ForenSynths_test/stylegan"),
       ("GauGAN", "ForenSynths_test/gaugan"), ("StarGAN", "ForenSynths_test/stargan"),
       ("DeepFakes", "ForenSynths_test/deepfake"),
       ("Guided", "DiffusionForensics/guided"), ("LDM-200", "DiffusionForensics/ldm_200"),
       ("LDM-200cfg", "DiffusionForensics/ldm_200_cfg"), ("LDM-100", "DiffusionForensics/ldm_100"),
       ("GLIDE-100-27", "DiffusionForensics/glide_100_27"), ("GLIDE-50-27", "DiffusionForensics/glide_50_27"),
       ("GLIDE-100-10", "DiffusionForensics/glide_100_10"), ("DALLE", "DiffusionForensics/dalle")]
SELF9 = [(n, f"selfgan/{n}") for n in ["AttGAN", "BEGAN", "CramerGAN", "InfoMaxGAN", "MMDGAN",
                                       "RelGAN", "S3GAN", "SNGAN", "STGAN"]]
GENIMAGE_TEST = os.path.expanduser(os.environ.get(
    "GENIMAGE_TEST_ROOT", "/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test"))
GENIMAGE = [(g, g) for g in ["Midjourney", "stable_diffusion_v_1_4", "stable_diffusion_v_1_5", "ADM",
                             "Glide", "wukong", "VQDM", "biggan"]]
WILDRF_TEST = os.path.expanduser("~/workspace/NPR-DeepfakeDetection-main2/datasets/WildRF/test")
WILDRF = [("Facebook", "facebook"), ("Reddit", "reddit"), ("Twitter", "twitter")]
IMG_EXT = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp"}
TF = T.Compose([T.Lambda(lambda im: translate_duplicate(im, 256)), T.CenterCrop(256), T.ToTensor()])
# WildRF table (analysis/eval_wildrf.py): whole image resized to 256x256, no crop
TF_RESIZE = T.Compose([T.Resize((256, 256)), T.ToTensor()])
SETS = {  # key -> (root, subsets, transform)
    "ufd": (GT, None, TF), "selfsyn": (GT, None, TF),
    "genimage": (GENIMAGE_TEST, GENIMAGE, TF),     # Table 4 (main_table protocol, no resize)
    "wildrf": (WILDRF_TEST, WILDRF, TF_RESIZE),     # WildRF table (submitted version: resize at test only)
    "wildrf_native": (WILDRF_TEST, WILDRF, TF),     # WildRF with the training preprocessing (tile + crop, no resize)
    # aspect-preserving: shorter side to 256, then center crop 256x256 (no anisotropic stretching)
    "wildrf_aspect": (WILDRF_TEST, WILDRF, T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor()])),
}


def gather(d, cap=None):
    reals, fakes = [], []
    for dp, _dirs, fs in os.walk(d):
        parts = [p.lower() for p in dp.split(os.sep)]
        lbl = next((0 if p in ("0_real", "real") else 1 for p in reversed(parts)
                    if p in ("0_real", "real", "1_fake", "fake")), None)
        if lbl is None:
            continue
        for f in sorted(fs):
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                (fakes if lbl else reals).append(os.path.join(dp, f))
    if cap:
        reals, fakes = reals[:cap], fakes[:cap]
    return reals, fakes


class SubsetDS(Dataset):
    def __init__(self, reals, fakes, v1, tf=TF):
        self.items = [(p, 0) for p in reals] + [(p, 1) for p in fakes]
        self.reals, self.v1, self.tf = reals, v1, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        try:
            im = Image.open(p).convert("RGB")
            if self.v1 and y == 1:
                ref = Image.open(self.reals[zlib.crc32(p.encode()) % len(self.reals)])
                sub = JpegImagePlugin.get_sampling(ref)
                buf = io.BytesIO()
                im.save(buf, "JPEG", qtables=ref.quantization, subsampling=sub if sub in (0, 1, 2) else 2)
                buf.seek(0)
                im = Image.open(buf).convert("RGB")
        except Exception as e:
            print(f"[warn] {p}: {e}")
            im = Image.new("RGB", (256, 256))
        return self.tf(im), y


def sig(x):
    return 1 / (1 + np.exp(-x.astype(np.float64)))


def metrics(lb, lp, y):
    pb, pp = sig(lb), sig(lp)
    out = {}
    for name, pred, prob in (("BCPR", lb > 0, pb), ("PiD", lp > 0, pp), ("MORD", lb + lp > 0, 0.5 * pb + 0.5 * pp)):
        out[name] = (np.mean(pred.astype(int) == y), average_precision_score(y, prob) if 0 < y.sum() < len(y) else np.nan)
    return out


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--ckpt", required=True)
    pa.add_argument("--tag", required=True)
    pa.add_argument("--sets", default="ufd,selfsyn")
    pa.add_argument("--v1_diffusion", action="store_true")
    pa.add_argument("--cap", type=int, default=None, help="images per class per subset (quick tests)")
    pa.add_argument("--bootstrap", type=int, default=500)
    pa.add_argument("--batch_size", type=int, default=64)
    pa.add_argument("--num_workers", type=int, default=8)
    pa.add_argument("--out_dir", default="results/ufd_ci")
    pa.add_argument("--pid_ckpt", default=None,
                    help="take the PiD branch from this checkpoint (for BCPR-only checkpoints)")
    pa.add_argument("--bcpr_q", type=float, default=None,
                    help="BCPR coefficient step of the checkpoint (q ablation checkpoints store no config)")
    pa.add_argument("--bcpr_block", type=int, default=None, help="BCPR block size k of the checkpoint")
    pa.add_argument("--bcpr_no_quant_v", action="store_true", help="checkpoint trained without basis quantization")
    a = pa.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mb, mp = load_branch(a.ckpt, "bcpr", dev), load_branch(a.pid_ckpt or a.ckpt, "pid", dev)
    if a.bcpr_q is not None:
        mb.bcpr_cfg = dict(mb.bcpr_cfg or {}, q=a.bcpr_q)
    if a.bcpr_block is not None:
        mb.bcpr_cfg = dict(mb.bcpr_cfg or {}, block=a.bcpr_block)
    if a.bcpr_no_quant_v:
        mb.bcpr_cfg = dict(mb.bcpr_cfg or {}, quant_v=False)
    rng = np.random.default_rng(0)
    os.makedirs(a.out_dir, exist_ok=True)
    report, md = {"ckpt": a.ckpt, "v1_diffusion": a.v1_diffusion}, []

    for key in a.sets.split(","):
        root, gens, tf = SETS[key]
        gens = gens or (UFD if key == "ufd" else SELF9)
        per = {}
        for name, sub in gens:
            reals, fakes = gather(os.path.join(root, sub), a.cap)
            v1 = a.v1_diffusion and sub.startswith("DiffusionForensics")
            ld = DataLoader(SubsetDS(reals, fakes, v1, tf), batch_size=a.batch_size, num_workers=a.num_workers)
            LB, LP, Y = [], [], []
            with torch.no_grad():
                for x, y in ld:
                    x = x.to(dev)
                    LB.append(mb(x)[:, 0].cpu().numpy()); LP.append(mp(x)[:, 0].cpu().numpy()); Y.append(y.numpy())
            per[name] = (np.concatenate(LB), np.concatenate(LP), np.concatenate(Y).astype(int))
            m = metrics(*per[name])
            print(f"[{key}] {name:14s} n={len(per[name][2]):5d}  Acc B/P/M = "
                  + " ".join(f"{m[k][0]*100:.2f}" for k in ("BCPR", "PiD", "MORD")), flush=True)
        np.savez_compressed(os.path.join(a.out_dir, f"{a.tag}_{key}{'_v1diff' if a.v1_diffusion else ''}.npz"),
                            **{f"{n}__{c}": arr for n, v in per.items() for c, arr in zip(("lb", "lp", "y"), v)})

        point = {n: metrics(*v) for n, v in per.items()}
        mean = {k: (np.mean([point[n][k][0] for n in per]), np.mean([point[n][k][1] for n in per])) for k in ("BCPR", "PiD", "MORD")}
        boots = {k: [] for k in ("BCPR", "PiD", "MORD")}
        for _ in range(a.bootstrap):
            acc_b = {k: [] for k in boots}; ap_b = {k: [] for k in boots}
            for n, (lb, lp, y) in per.items():
                idx = np.concatenate([rng.choice(np.where(y == c)[0], size=(y == c).sum(), replace=True) for c in (0, 1)])
                mm = metrics(lb[idx], lp[idx], y[idx])
                for k in boots:
                    acc_b[k].append(mm[k][0]); ap_b[k].append(mm[k][1])
            for k in boots:
                boots[k].append((np.mean(acc_b[k]), np.mean(ap_b[k])))
        boots = {k: np.array(v) for k, v in boots.items()}
        ci = lambda arr: [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
        res = {k: {"mAcc": mean[k][0], "mAcc_ci": ci(boots[k][:, 0]), "mAP": mean[k][1], "mAP_ci": ci(boots[k][:, 1])}
               for k in boots}
        for other in ("PiD", "BCPR"):
            res[f"MORD-{other}"] = {"mAcc": mean["MORD"][0] - mean[other][0],
                                    "mAcc_ci": ci(boots["MORD"][:, 0] - boots[other][:, 0]),
                                    "mAP": mean["MORD"][1] - mean[other][1],
                                    "mAP_ci": ci(boots["MORD"][:, 1] - boots[other][:, 1])}
        report[key] = {"per_subset": {n: {k: list(map(float, v)) for k, v in m.items()} for n, m in point.items()},
                       "summary": res}
        md += [f"## {key} ({a.tag}{', diffusion fakes JPEG-matched' if a.v1_diffusion else ''})", "",
               "| | mAcc (%) [95% CI] | mAP (%) [95% CI] |", "|---|---|---|"]
        for k, r in res.items():
            md.append(f"| {k} | {r['mAcc']*100:.2f} [{r['mAcc_ci'][0]*100:.2f}, {r['mAcc_ci'][1]*100:.2f}] | "
                      f"{r['mAP']*100:.2f} [{r['mAP_ci'][0]*100:.2f}, {r['mAP_ci'][1]*100:.2f}] |")
        md.append("")
        print("\n".join(md[-(len(res) + 4):]), flush=True)

    suffix = "_v1diff" if a.v1_diffusion else ""
    json.dump(report, open(os.path.join(a.out_dir, f"{a.tag}{suffix}.json"), "w"), indent=1)
    open(os.path.join(a.out_dir, f"{a.tag}{suffix}.md"), "w").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
