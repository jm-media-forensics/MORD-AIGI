# -*- coding: utf-8 -*-
"""
Run ~/MORD-AIGI/NPR/train_npr_paired.py with a chosen seed. The original script
hard-codes seed_all(100); this wrapper imports it unchanged, replaces seed_all and calls
its main(). All other arguments are passed through.

--no_resize drops the script's Resize(256,256): training crops are taken at native
resolution (small images are still tiled) and validation uses a native-resolution
center crop, matching train_branch.py --no_resize.

  python train_npr_seed.py --seed 2 --name npr_encv1_s2 --dataroot /mnt/data/reviewcode_data/encctrl/v1/ \
      --classes stable_diffusion_v_1_4 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset mild \
      --checkpoints_dir ~/reviewcode/checkpoints
"""
import argparse
import os
import sys

NPR_DIR = os.path.join(os.path.expanduser(os.environ.get("MORD_REPO", "~/MORD-AIGI")), "NPR")
sys.path.insert(0, NPR_DIR)


def main():
    pa = argparse.ArgumentParser(add_help=False)
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--no_resize", action="store_true")
    a, rest = pa.parse_known_args()
    sys.argv = [os.path.join(NPR_DIR, "train_npr_paired.py")] + rest
    import train_npr_paired as npr
    orig = npr.seed_all
    npr.seed_all = lambda seed=100: orig(a.seed)

    if a.no_resize:
        import torchvision.transforms as T
        tr_init, va_init = npr.PairedNPRDataset.__init__, npr.ValNPRDataset.__init__

        def tr(self, *args, **kw):
            tr_init(self, *args, **kw)
            self.resize = lambda im: im

        def va(self, *args, **kw):
            va_init(self, *args, **kw)
            self.resize = T.Compose([T.Lambda(lambda im: npr.translate_duplicate(im, 256)), T.CenterCrop(256)])

        npr.PairedNPRDataset.__init__, npr.ValNPRDataset.__init__ = tr, va

    print(f"[train_npr_seed] seed = {a.seed} (original script uses 100), no_resize = {a.no_resize}", flush=True)
    npr.main()


if __name__ == "__main__":
    main()
