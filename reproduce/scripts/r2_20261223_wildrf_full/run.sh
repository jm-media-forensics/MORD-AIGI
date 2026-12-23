#!/bin/bash
cd ~/reviewcode
export PYTHONPATH=$HOME/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
W=$HOME/reviewcode/r2_20261223_wildrf_full
for pair in 1:52 2:81 3:94; do s=${pair%%:*}; EP=${pair##*:}
  $PY $W/ufd_ci_full.py --ckpt $C/wild_resize_lr4e4_s${s}_bcpr/model_epoch_$EP.pth --pid_ckpt $C/wild_resize_lr4e4_s${s}_pid/model_epoch_$EP.pth \
    --tag wildrf_full_s${s} --sets wildrf --bootstrap 500 --out_dir $W/results > $W/logs/s${s}.log 2>&1 || { echo "seed $s FAILED"; exit 1; }
  echo "$(date "+%F %T") seed $s done"
done
echo ALL DONE
