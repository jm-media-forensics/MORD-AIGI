#!/bin/bash
# WildRF, one preprocessing everywhere (resize to 256x256): cache -> train BCPR and PiD (in parallel)
# -> validation scan (best MORD AP) -> test with bootstrap CIs -> branch complementarity.
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
W=~/workspace/NPR-DeepfakeDetection-main2/datasets/WildRF
ts() { date '+%F %T'; }
echo "$(ts) cache"; $PY wild_resize.py cache
echo "$(ts) train"
$PY wild_resize.py train --branch bcpr --out $C/wild_resize_bcpr > logs/wild_resize_bcpr.log 2>&1 &
$PY wild_resize.py train --branch pid --out $C/wild_resize_pid > logs/wild_resize_pid.log 2>&1 &
wait
[ -f $C/wild_resize_bcpr/done.json ] && [ -f $C/wild_resize_pid/done.json ] || { echo "$(ts) train FAILED"; exit 1; }
echo "$(ts) scan"
$PY wild_resize.py scan --bcpr $C/wild_resize_bcpr --pid $C/wild_resize_pid > results/wild_resize_scan.txt 2>&1
tail -1 results/wild_resize_scan.txt
EP=$(grep -oE "SELECTED \(best val MORD AP\): epoch [0-9]+" results/wild_resize_scan.txt | grep -oE "[0-9]+$")
$PY ufd_ci.py --ckpt $C/wild_resize_bcpr/model_epoch_$EP.pth --pid_ckpt $C/wild_resize_pid/model_epoch_$EP.pth \
  --tag wildrf_resize_ep$EP --sets wildrf --bootstrap 500 --out_dir results/ufd_ci > logs/wildrf_resize_eval.log 2>&1
cat results/ufd_ci/wildrf_resize_ep$EP.md; grep -E "^\[wildrf\]" logs/wildrf_resize_eval.log
echo "$(ts) wild resize done (epoch $EP)"
