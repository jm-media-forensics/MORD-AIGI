"""Choose a common epoch for independently trained branches by WildRF val MORD AP."""
import argparse
import glob
import json
import os
import re

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from branch_model import load_branch


class Validation(Dataset):
    def __init__(self, root):
        self.items = []
        for label, name in ((0, "0_real"), (1, "1_fake")):
            folder = os.path.join(root, name)
            self.items += [(os.path.join(folder, filename), label)
                           for filename in sorted(os.listdir(folder))
                           if os.path.isfile(os.path.join(folder, filename))]
        self.tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as im:
            return self.tf(im.convert("RGB")), label


def epoch_paths(folder):
    matches = {}
    for path in glob.glob(os.path.join(folder, "model_epoch_*.pth")):
        match = re.search(r"model_epoch_(-?\d+)\.pth$", path)
        if match:
            matches[int(match.group(1))] = path
    return matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bcpr_dir", required=True)
    parser.add_argument("--pid_dir", required=True)
    parser.add_argument("--val_dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    bcpr_paths, pid_paths = epoch_paths(args.bcpr_dir), epoch_paths(args.pid_dir)
    if bcpr_paths.keys() != pid_paths.keys() or len(bcpr_paths) != 101:
        raise RuntimeError("Expected matching WildRF checkpoints for epochs -1 through 99")
    if sorted(bcpr_paths) != list(range(-1, 100)):
        raise RuntimeError("WildRF checkpoint epoch range differs from -1..99")
    data = Validation(args.val_dir)
    if len(data) != 398:
        raise RuntimeError(f"Expected 398 WildRF validation images, found {len(data)}")
    loader = DataLoader(data, batch_size=32, num_workers=4)
    batches = [images for images, _ in loader]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels = np.array([label for _, label in data.items])
    rows = []
    for epoch in sorted(bcpr_paths):
        bcpr = load_branch(bcpr_paths[epoch], "bcpr", device)
        pid = load_branch(pid_paths[epoch], "pid", device)
        lb, lp = [], []
        with torch.inference_mode():
            for images in batches:
                images = images.to(device)
                lb.append(bcpr(images)[:, 0].cpu())
                lp.append(pid(images)[:, 0].cpu())
        logits_b = torch.cat(lb).numpy()
        logits_p = torch.cat(lp).numpy()
        prob_b = 1 / (1 + np.exp(-logits_b))
        prob_p = 1 / (1 + np.exp(-logits_p))
        prob = (prob_b + prob_p) / 2
        row = {"epoch": epoch,
               "bcpr_accuracy": float(np.mean((prob_b >= 0.5) == labels)),
               "pid_accuracy": float(np.mean((prob_p >= 0.5) == labels)),
               "mord_accuracy": float(np.mean((prob >= 0.5) == labels)),
               "mord_ap": float(average_precision_score(labels, prob))}
        rows.append(row)
        print(f"epoch={epoch} MORD val AP={row['mord_ap']:.5f} accuracy={row['mord_accuracy']:.5f}", flush=True)
    best = max(rows, key=lambda row: row["mord_ap"])
    output = {"selection": "highest validation MORD AP; earliest epoch on tie",
              "validation_images": len(data), "selected_epoch": best["epoch"],
              "selected": best, "epochs": rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"selected epoch={best['epoch']} MORD val AP={best['mord_ap']:.5f}", flush=True)


if __name__ == "__main__":
    main()
