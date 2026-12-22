# -*- coding: utf-8 -*-
"""
Export per-image logits of several detectors on the Table 5 evaluation pool
(checklist 0.4).

Pool = the one used by `eval_mord_all.py --robust_pooled --robust_cap 800`: for every
generator folder under --test_root, the first 800 files (sorted) of 0_real/ and of
1_fake/. Conditions = clean + the 11 perturbations of Table 5.

Every image is decoded and perturbed ONCE per condition, and the same perturbed image
is fed to all models, so detectors are compared on identical inputs (this also makes
the random Gaussian-noise realisation identical across models without seeding).
After the perturbation each model gets its own native preprocessing, taken from the
original scripts in ~/MORD-AIGI (imported, not modified):

  mord    eval_mord_all.LabeledDataset: tile-if-small -> Resize(256,256) -> CenterCrop(256) -> ToTensor
  npr     NPR/eval_npr.py (crop_mode=resize): Resize(256,256) -> ToTensor
  univfd  UnivFD/eval_univfd.py: Resize(224,bicubic) -> CenterCrop(224) -> ToTensor -> CLIP-Normalize, fp16

NPR / UnivFD evaluation additionally shrinks images whose long side exceeds 1536 px
before perturbing (max_load_side); that step is reproduced here for those two models.

  python dump_logits.py --test_root /mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test \
      --model mord:mord_s1:~/workspace/FPCA/checkpoints/cfpr_sdv4_paired_mild/model_epoch_last.pth \
      --model npr:npr:~/workspace/FPCA/checkpoints/npr_sdv4_paired_mild/model_epoch_last.pth \
      --model univfd:univfd:~/workspace/FPCA/checkpoints/univfd_genimage_mild_cont/fc_last.pth \
      --out_dir logits/table5_pool

Single branches trained separately (train_branch.py) are loaded with kind bcpr / pid,
e.g. --model bcpr:bcpr_s2:checkpoints/bcpr_s2/model_last.pth

Output: <out_dir>/<tag>.npz with arrays `labels`, `gens`, `gen_names`, `paths`,
`conditions`, and `logits_<condition>` of shape [N, 2] (mord: col 0 = BCPR, col 1 = PiD)
or [N, 1] (bcpr, pid, npr, univfd).
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True
MORD = os.path.expanduser(os.environ.get("MORD_REPO", "~/MORD-AIGI"))
sys.path.insert(0, MORD)
from eval_mord_all import apply_perturbation, translate_duplicate, load_model  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CONDITIONS = ["clean", "jpeg_95", "jpeg_85", "jpeg_75", "blur_0.5", "blur_1.0", "blur_2.0",
              "noise_0.01", "noise_0.02", "noise_0.05", "resize_0.5", "resize_0.7"]
MAX_LOAD_SIDE = 1536
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_pool(test_root, cap):
    paths, labels, gens, names = [], [], [], []
    for gi, g in enumerate(sorted(d for d in os.listdir(test_root)
                                  if os.path.isdir(os.path.join(test_root, d)))):
        names.append(g)
        for lbl, sub in ((0, "0_real"), (1, "1_fake")):
            d = os.path.join(test_root, g, sub)
            if not os.path.isdir(d):
                continue
            fs = [f for f in sorted(os.listdir(d)) if os.path.splitext(f)[1].lower() in IMG_EXT]
            if cap:
                fs = fs[:cap]
            paths += [os.path.join(d, f) for f in fs]
            labels += [lbl] * len(fs)
            gens += [gi] * len(fs)
    return paths, np.array(labels), np.array(gens), names


_MORD_TF = T.Compose([T.Lambda(lambda im: translate_duplicate(im, 256)), T.Resize((256, 256)),
                      T.CenterCrop(256), T.ToTensor()])
NO_THUMBNAIL = {"mord", "bcpr", "pid"}   # MORD-family evaluation does not shrink large images
TRANSFORMS = {
    "mord": _MORD_TF, "bcpr": _MORD_TF, "pid": _MORD_TF,
    "npr": T.Compose([T.Resize((256, 256)), T.ToTensor()]),
    "freqnet": T.Compose([T.Resize((256, 256)), T.ToTensor()]),   # same as NPR; ImageNet norm is in the model
    "univfd": T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                         T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)]),
}


def use_native_resolution():
    """--no_resize: MORD-family and NPR models see a native-resolution 256x256 center crop
    (small images tiled first) instead of a Resize(256,256). UnivFD keeps CLIP preprocessing."""
    native = T.Compose([T.Lambda(lambda im: translate_duplicate(im, 256)), T.CenterCrop(256), T.ToTensor()])
    for k in ("mord", "bcpr", "pid", "npr"):
        TRANSFORMS[k] = native


def perturb(img, condition):
    """A condition may compose several perturbations, applied left to right,
    e.g. "resize_0.5+jpeg_75" = downscale-upscale, then JPEG QF 75 (social-media-like)."""
    for part in condition.split("+"):
        img = apply_perturbation(img, part)
    return img


class PoolDataset(Dataset):
    def __init__(self, paths, condition, kinds):
        self.paths, self.condition, self.kinds = paths, condition, sorted(set(kinds))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        out = {}
        try:
            img = Image.open(self.paths[i]).convert("RGB")
            pert = perturb(img, self.condition)
            if max(img.size) > MAX_LOAD_SIDE and any(k not in NO_THUMBNAIL for k in self.kinds):
                small = img.copy()
                small.thumbnail((MAX_LOAD_SIDE, MAX_LOAD_SIDE), Image.BICUBIC)
                pert_small = perturb(small, self.condition)
            else:
                pert_small = pert
            for k in self.kinds:
                out[k] = TRANSFORMS[k](pert if k in NO_THUMBNAIL else pert_small)
        except Exception as e:  # mirror the original scripts: unreadable -> blank image
            print(f"[warn] {self.paths[i]}: {e}")
            blank = Image.new("RGB", (256, 256))
            for k in self.kinds:
                out[k] = TRANSFORMS[k](blank)
        return out


def load_detector(kind, path, dev):
    if kind == "mord":
        return load_model(path, dev)
    if kind in ("bcpr", "pid"):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from branch_model import load_branch
        return load_branch(path, kind, dev)
    if kind == "npr":
        mod = _load_module("npr_resnet", os.path.join(MORD, "NPR", "networks", "resnet.py"))
        m = mod.resnet50(num_classes=1)
        sd = torch.load(path, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd) if isinstance(sd, dict) else sd
        missing, unexpected = m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()},
                                                strict=False)
        if missing or unexpected:
            print(f"[npr] missing={missing[:4]} unexpected={unexpected[:4]}")
        return m.to(dev).eval()
    if kind == "freqnet":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from freqnet_model import load_freqnet
        return load_freqnet(path, dev)
    if kind == "univfd":
        mod = _load_module("univfd_eval", os.path.join(MORD, "UnivFD", "eval_univfd.py"))
        return mod.load_univfd(path, "ViT-L/14", dev)
    raise ValueError(kind)


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--test_root", required=True)
    pa.add_argument("--cap", type=int, default=800, help="images per class per generator")
    pa.add_argument("--model", action="append", required=True,
                    help="kind:tag:path, kind in mord|bcpr|pid|npr|freqnet|univfd (bcpr/pid: single-branch "
                         "checkpoint from train_branch.py, or that half of a two-branch checkpoint)")
    pa.add_argument("--conditions", default=",".join(CONDITIONS))
    pa.add_argument("--batch_size", type=int, default=64)
    pa.add_argument("--num_workers", type=int, default=8)
    pa.add_argument("--out_dir", default="logits/table5_pool")
    pa.add_argument("--no_resize", action="store_true", help="native-resolution center crop (see use_native_resolution)")
    a = pa.parse_args()
    if a.no_resize:
        use_native_resolution()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = []
    for m in a.model:
        kind, tag, path = m.split(":", 2)
        specs.append((kind, tag, load_detector(kind, os.path.expanduser(path), dev), os.path.expanduser(path)))
    kinds = [s[0] for s in specs]
    conds = a.conditions.split(",")

    paths, labels, gens, names = build_pool(a.test_root, a.cap)
    print(f"pool: {len(paths)} images, {len(names)} generators {names}, "
          f"{int((labels == 0).sum())} real / {int((labels == 1).sum())} fake")
    store = {tag: {} for _, tag, _, _ in specs}

    for cond in conds:
        t0 = time.time()
        ld = DataLoader(PoolDataset(paths, cond, kinds), batch_size=a.batch_size,
                        num_workers=a.num_workers, shuffle=False)
        buf = {tag: [] for _, tag, _, _ in specs}
        with torch.no_grad():
            for batch in ld:
                for kind, tag, model, _ in specs:
                    x = batch[kind].to(dev, non_blocking=True)
                    if kind == "univfd":
                        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                            o = model(x)
                        o = o[:, :1].float()
                    elif kind == "mord":
                        o = model(x)[:, :2]
                    else:
                        o = model(x)[:, :1]
                    buf[tag].append(o.cpu().numpy())
        msg = []
        for kind, tag, _, _ in specs:
            L = np.concatenate(buf[tag]).astype(np.float32)
            store[tag][cond] = L
            msg.append(f"{tag}=" + "/".join(f"{np.mean((L[:, j] > 0) == labels) * 100:.1f}"
                                             for j in range(L.shape[1])))
        print(f"[{cond:10s}] {time.time() - t0:5.0f}s  Acc: " + "  ".join(msg), flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    for kind, tag, _, path in specs:
        f = os.path.join(a.out_dir, f"{tag}.npz")
        np.savez_compressed(f, labels=labels, gens=gens, gen_names=np.array(names), paths=np.array(paths),
                            conditions=np.array(conds), kind=kind, checkpoint=path,
                            **{f"logits_{c}": store[tag][c] for c in conds})
        print("wrote", f)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from r2_20261215.gpu_lock import gpu_task
    with gpu_task():
        main()
