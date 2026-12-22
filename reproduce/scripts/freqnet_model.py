# -*- coding: utf-8 -*-
"""
FreqNet (Tan et al., AAAI 2024) for the matched comparison (R1-7).

The network is the official implementation (third_party/FreqNet/networks/freqnet.py, cloned from
github.com/chuangchuangtan/FreqNet-DeepfakeDetection, commit 2c6bd02), imported unchanged. The
official data pipeline normalizes inputs with the ImageNet mean/std; here that normalization is
done inside the model, so FreqNet can use exactly the same [0,1] tensors (and the same paired
training / evaluation pipeline) as NPR.
"""
import importlib.util
import os

import torch
import torch.nn as nn

FREQNET_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "FreqNet", "networks", "freqnet.py")
_spec = importlib.util.spec_from_file_location("freqnet_official", FREQNET_PY)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FreqNetNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = _mod.FreqNet()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def load_freqnet(path, device="cpu"):
    m = FreqNetNorm()
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd
    m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
    return m.to(device).eval()
