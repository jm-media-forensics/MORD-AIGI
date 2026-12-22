"""Write a NUL-delimited tar file list matching dump_logits.py --cap 800."""
import argparse
import os
from pathlib import Path


EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cap", type=int, default=800)
    args = parser.parse_args()
    root = Path(args.root)
    files = []
    for generator in sorted(p for p in root.iterdir() if p.is_dir()):
        for sub in ("0_real", "1_fake"):
            folder = generator / sub
            selected = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in EXT][:args.cap]
            if len(selected) != args.cap:
                raise ValueError(f"{folder}: expected {args.cap}, found {len(selected)}")
            files += [p.relative_to(root) for p in selected]
    with open(args.out, "wb") as stream:
        for path in files:
            stream.write(os.fsencode(path) + b"\0")
    print(f"Wrote {len(files)} paths from {root}")


if __name__ == "__main__":
    main()
