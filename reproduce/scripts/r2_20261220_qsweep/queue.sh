#!/bin/bash
# EXP-25: FM, BCPR coefficient step q = 0.012 / 0.048, seeds 1-3, paired same-run eval.
set -u
cd /home/ubuntu/reviewcode
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
W=r2_20261220_qsweep
DATA=/mnt/data/reviewcode_data/encctrl/v1
mkdir -p $W/logs
train(){ local q=$1 s=$2 tag=$3; local name=r2_qsweep_${tag}_bcpr_s$s
  [ -f checkpoints/$name/done.json ] && return 0
  $PY -u r2_20261215/train_branch_resumable.py --branch bcpr --seed $s --name $name \
    --dataroot $DATA --val_dir $DATA/val/stable_diffusion_v_1_4 --classes stable_diffusion_v_1_4 \
    --batch_size 64 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive \
    --num_threads 8 --save_every 0 --bcpr_q $q >> $W/logs/train_$name.log 2>&1
}
for s in 1 2 3; do
  echo "$(date -Is) seed $s start"
  train 0.012 $s q012 & p1=$!
  train 0.048 $s q048 & p2=$!
  wait $p1; wait $p2
  train 0.012 $s q012; train 0.048 $s q048      # sequential resume if a parallel arm failed
  for t in q012 q048; do [ -f checkpoints/r2_qsweep_${t}_bcpr_s$s/done.json ] || { echo "FAIL train $t s$s"; exit 1; }; done
  sfx=$([ $s = 1 ] && echo _s1 || echo _s$s)
  mkdir -p logits/r2_qsweep_s$s
  $PY dump_logits.py --test_root $DATA/test --cap 800 \
    --model bcpr:default_s$s:checkpoints/bcpr_encv1agg$sfx/model_last.pth \
    --model pid:pid_s$s:checkpoints/pid_encv1agg$sfx/model_last.pth \
    --model bcpr:q012_s$s:checkpoints/r2_qsweep_q012_bcpr_s$s/model_last.pth \
    --model bcpr:q048_s$s:checkpoints/r2_qsweep_q048_bcpr_s$s/model_last.pth \
    --out_dir logits/r2_qsweep_s$s > $W/logs/eval_s$s.log 2>&1 || { echo "FAIL eval s$s"; exit 1; }
  echo "$(date -Is) seed $s done"
done
$PY $W/summary.py > $W/logs/summary.log 2>&1 && echo "$(date -Is) ALL DONE" || echo "FAIL summary"
