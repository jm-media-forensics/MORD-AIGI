"""Check that a stopped run resumes to exactly the same final weights."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


def main():
    with tempfile.TemporaryDirectory(prefix="mord_resume_", dir="/root/autodl-tmp") as tmp:
        root = Path(tmp)
        train = root / "data" / "train" / "stable_diffusion_v_1_4"
        source = Path("/root/autodl-tmp/r2_data/raw/train/stable_diffusion_v_1_4")
        for kind in ("0_real", "1_fake"):
            target = train / kind
            target.mkdir(parents=True)
            images = sorted((source / kind).iterdir())[:2]
            for i, path in enumerate(images):
                (target / f"{i}{path.suffix}").symlink_to(path)

        entry = Path(__file__).with_name("cloud3090_train_entry.py")
        base = [sys.executable, str(entry), "--branch", "pid", "--seed", "7",
                "--dataroot", str(root / "data"), "--val_dir", str(root / "missing_val"),
                "--classes", "stable_diffusion_v_1_4", "--batch_size", "2",
                "--lr", "0.0004", "--niter", "1", "--cropSize", "224",
                "--aug_preset", "aggressive", "--aug_weight", "0",
                "--num_threads", "2", "--gpu_ids", "-1", "--save_every", "0",
                "--checkpoints_dir", str(root / "checkpoints")]
        env = dict(os.environ, MORD_REPO="/root/MORD-AIGI")

        def run(name, extra=()):
            proc = subprocess.run(base + ["--name", name] + list(extra), cwd="/root/reviewcode",
                                  env=env, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=300)
            if proc.returncode:
                raise RuntimeError(proc.stdout[-3000:])
            return proc.stdout

        run("reference")
        first = run("resumed", ("--stop_after_epoch", "-1"))
        assert "stopped after epoch -1" in first
        second = run("resumed")
        assert "resumed from completed epoch -1" in second
        a = torch.load(root / "checkpoints/reference/model_last.pth", map_location="cpu", weights_only=False)["model"]
        b = torch.load(root / "checkpoints/resumed/model_last.pth", map_location="cpu", weights_only=False)["model"]
        assert a.keys() == b.keys()
        assert all(torch.equal(a[key], b[key]) for key in a)
        print("RESUME_TEST_OK: stopped and uninterrupted final model weights are identical", flush=True)


if __name__ == "__main__":
    main()
