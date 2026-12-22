#!/bin/bash
# Quick check of the v5 encoding on a few images, then launch the full v5 pipeline.
cd ~/reviewcode
sed -i 's/\r$//' run_encctrl.sh
PY=~/anaconda3/envs/npr/bin/python
T=/tmp/enc5_check
rm -rf $T
$PY make_encoded_sets.py --variant v5 --out $T --train_cap 5 --test_cap 3 | tail -1
$PY - <<'EOF'
import os
from PIL import Image, JpegImagePlugin
d = "/tmp/enc5_check/test/Midjourney"
for c in ("0_real", "1_fake"):
    f = sorted(os.listdir(f"{d}/{c}"))[0]
    im = Image.open(f"{d}/{c}/{f}")
    print(c, f, im.format, im.size, "sub", JpegImagePlugin.get_sampling(im),
          "q0", list(im.quantization[0])[:4], "exif", "exif" in im.info)
EOF
rm -rf $T
setsid nohup bash run_encctrl.sh v5 > logs/run_encctrl_v5.log 2>&1 < /dev/null &
echo launched
