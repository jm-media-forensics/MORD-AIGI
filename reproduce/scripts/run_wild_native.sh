#!/bin/bash
# WildRF with the training preprocessing (tile + center crop 256, no resize) at validation and test:
# 1) scan all epochs on the WildRF validation split, select the epoch with the best MORD AP;
# 2) evaluate that epoch on the three test platforms (bootstrap CIs);
# 3) branch complementarity (Pearson r, error Jaccard) on val and each test platform.
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
NC=~/workspace/NPR-DeepfakeDetection-main2/checkpoints/wild
W=~/workspace/NPR-DeepfakeDetection-main2/datasets/WildRF
$PY wild_val_scan.py --native > logs/wild_val_scan_native.log 2>&1
grep -E "Top 5|SELECTED" results/wild_val_scan_native.txt
EP=$(grep -oE "SELECTED \(best val MORD AP\): epoch [0-9]+" results/wild_val_scan_native.txt | grep -oE "[0-9]+$")
echo "selected epoch $EP"
$PY ufd_ci.py --ckpt $NC/model_epoch_$EP.pth --tag wildrf_native_ep$EP --sets wildrf_native --bootstrap 500 \
  --out_dir results/ufd_ci > logs/wildrf_native_ep$EP.log 2>&1
cat results/ufd_ci/wildrf_native_ep$EP.md
grep -E "^\[wildrf_native\]" logs/wildrf_native_ep$EP.log
$PY comp_rj.py --ckpt $NC/model_epoch_$EP.pth --root $W/val --tag wildrf_val_native_ep$EP 2>&1 | grep tag
for p in facebook reddit twitter; do
  $PY comp_rj.py --ckpt $NC/model_epoch_$EP.pth --root $W/test/$p --tag wildrf_test_${p}_native_ep$EP 2>&1 | grep tag
done
echo "wild native done"
