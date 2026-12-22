#!/bin/bash
# WildRF, original protocol (resize to 256 for train/val/test, RandomCrop 224 in training),
# lr 4e-4 as in the original run, seed 100. In parallel, the native-crop lr 4e-4 seed-1 run
# (run_wildrf_independent_lr4e4_s1.sh) is re-selected and tested with native crops.
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
W=~/workspace/NPR-DeepfakeDetection-main2/datasets/WildRF
OUT=results/wildrf_independent
ts() { date '+%F %T'; }
set -u

for b in bcpr pid; do
  if [ -e $C/wild_resize_lr4e4_$b ]; then echo "$(ts) $C/wild_resize_lr4e4_$b exists; inspect first"; exit 1; fi
done

echo "$(ts) train resize BCPR"
$PY wild_resize.py train --branch bcpr --lr 4e-4 --seed 100 --out $C/wild_resize_lr4e4_bcpr > logs/wild_resize_lr4e4_bcpr.log 2>&1 &
PB=$!

echo "$(ts) waiting for the native lr4e4 run to finish (12 GB GPU)"
while ! grep -q 'lr4e4_s1 complete' logs/run_wildrf_lr4e4_s1.log; do
  pgrep -f run_wildrf_independent_lr4e4 >/dev/null || { echo "$(ts) native run stopped without completing"; break; }
  sleep 60
done

echo "$(ts) train resize PiD"
$PY wild_resize.py train --branch pid --lr 4e-4 --seed 100 --out $C/wild_resize_lr4e4_pid > logs/wild_resize_lr4e4_pid.log 2>&1 &
PP=$!

wait $PB
echo "$(ts) native-crop selection and test of the native lr4e4 run"
if [ -s $C/wildrf_pid_lr4e4_s1/done.json ]; then
  $PY select_wildrf_native.py --bcpr_dir $C/wildrf_bcpr_lr4e4_s1 --pid_dir $C/wildrf_pid_lr4e4_s1 \
    --val_dir $W/val --out $OUT/selection_lr4e4_s1_native.json > logs/wildrf_lr4e4_s1_native_selection.log 2>&1
  EN=$($PY -c "import json; print(json.load(open('$OUT/selection_lr4e4_s1_native.json'))['selected_epoch'])")
  $PY ufd_ci.py --ckpt $C/wildrf_bcpr_lr4e4_s1/model_epoch_$EN.pth --pid_ckpt $C/wildrf_pid_lr4e4_s1/model_epoch_$EN.pth \
    --tag independent_lr4e4_s1_native --sets wildrf_native --bootstrap 500 --out_dir $OUT > logs/wildrf_lr4e4_s1_native_eval.log 2>&1
  echo "$(ts) native selected epoch $EN"
fi

wait $PP
[ -f $C/wild_resize_lr4e4_bcpr/done.json ] && [ -f $C/wild_resize_lr4e4_pid/done.json ] || { echo "$(ts) resize train FAILED"; exit 1; }
echo "$(ts) resize scan"
$PY wild_resize.py scan --bcpr $C/wild_resize_lr4e4_bcpr --pid $C/wild_resize_lr4e4_pid > results/wild_resize_lr4e4_scan.txt 2>&1
EP=$(grep -oE "SELECTED \(best val MORD AP\): epoch [0-9]+" results/wild_resize_lr4e4_scan.txt | grep -oE "[0-9]+$")
$PY ufd_ci.py --ckpt $C/wild_resize_lr4e4_bcpr/model_epoch_$EP.pth --pid_ckpt $C/wild_resize_lr4e4_pid/model_epoch_$EP.pth \
  --tag wildrf_resize_lr4e4_ep$EP --sets wildrf --bootstrap 500 --out_dir results/ufd_ci > logs/wildrf_resize_lr4e4_eval.log 2>&1
echo "$(ts) all done (resize epoch $EP)"
