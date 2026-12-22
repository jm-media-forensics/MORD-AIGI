#!/bin/bash
# Epoch-to-epoch variation of the paper's UFD model: evaluate epochs 40-49 and last on UFD.
# Usage: cd ~/reviewcode && setsid nohup bash run_epoch_scan.sh > logs/run_epoch_scan.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
R=~/workspace/NPR-DeepfakeDetection-main2/checkpoints/4class-resnet-car-cat-chair-horse-usetwomodelbig0.13New
mkdir -p results/epoch_scan
# quick version: 6 checkpoints, 500 images per class per subset (the same images for every checkpoint)
for e in ${EPOCHS:-40 42 44 46 48 last}; do
  echo "$(date '+%F %T') epoch $e"
  [ -f results/epoch_scan/ep$e.json ] || $PY ufd_ci.py --ckpt $R/model_epoch_$e.pth --tag ep$e --sets ufd \
    --cap ${CAP:-500} --bootstrap 1 --out_dir results/epoch_scan > logs/epoch_scan_$e.log 2>&1
done
$PY epoch_scan_summary.py | tee results/epoch_scan/summary.md
echo "$(date '+%F %T') epoch scan done"
