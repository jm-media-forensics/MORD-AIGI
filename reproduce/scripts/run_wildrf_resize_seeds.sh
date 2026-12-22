#!/bin/bash
# WildRF, original protocol (resize to 256 everywhere, RandomCrop 224 in training), lr 4e-4,
# branches trained separately, seeds 1-3. Per seed: BCPR and PiD in parallel -> validation scan
# (best MORD AP) -> test with bootstrap CIs. Then a mean +- std summary over seeds.
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
ts() { date '+%F %T'; }
set -u

for s in 1 2 3; do
  for b in bcpr pid; do
    if [ -e $C/wild_resize_lr4e4_s${s}_$b ]; then echo "$(ts) $C/wild_resize_lr4e4_s${s}_$b exists; inspect first"; exit 1; fi
  done
done

for s in 1 2 3; do
  echo "$(ts) seed $s: train BCPR and PiD"
  for b in bcpr pid; do
    $PY wild_resize.py train --branch $b --lr 4e-4 --seed $s --out $C/wild_resize_lr4e4_s${s}_$b \
      > logs/wild_resize_lr4e4_s${s}_$b.log 2>&1 &
  done
  wait
  [ -f $C/wild_resize_lr4e4_s${s}_bcpr/done.json ] && [ -f $C/wild_resize_lr4e4_s${s}_pid/done.json ] \
    || { echo "$(ts) seed $s train FAILED"; exit 1; }
  $PY wild_resize.py scan --bcpr $C/wild_resize_lr4e4_s${s}_bcpr --pid $C/wild_resize_lr4e4_s${s}_pid \
    > results/wild_resize_lr4e4_s${s}_scan.txt 2>&1
  EP=$(grep -oE "SELECTED \(best val MORD AP\): epoch [0-9]+" results/wild_resize_lr4e4_s${s}_scan.txt | grep -oE "[0-9]+$")
  $PY ufd_ci.py --ckpt $C/wild_resize_lr4e4_s${s}_bcpr/model_epoch_$EP.pth --pid_ckpt $C/wild_resize_lr4e4_s${s}_pid/model_epoch_$EP.pth \
    --tag wildrf_resize_lr4e4_s${s} --sets wildrf --bootstrap 500 --out_dir results/ufd_ci > logs/wildrf_resize_lr4e4_s${s}_eval.log 2>&1
  echo "$(ts) seed $s done (epoch $EP)"
done
$PY wildrf_seed_summary.py > results/wildrf_resize_lr4e4_seeds.md
cat results/wildrf_resize_lr4e4_seeds.md
echo "$(ts) all seeds done"
