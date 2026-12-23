#!/usr/bin/env bash
# EXP-27 queue: waits for r2_20261221_devprecheck to finish, then trains 6 runs and evaluates.
cd /home/ubuntu/reviewcode
W=/home/ubuntu/reviewcode/r2_20261222_variants3
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/encctrl/v1
Q=$W/queue_log.txt
echo "$(date -Is) waiting for devprecheck queue" >> $Q
for i in $(seq 1 1440); do
  grep -q "ALL DONE" r2_20261221_devprecheck/queue_log.txt && break
  sleep 60
done
grep -q "ALL DONE" r2_20261221_devprecheck/queue_log.txt || { echo "$(date -Is) FAIL devprecheck not finished" >> $Q; exit 1; }
declare -A V
V[qv0005]="--bcpr_qv 0.005"; V[qv002]="--bcpr_qv 0.02"; V[sp_fine3]="--bcpr_sigma_p 0.2 0.05 0.1"
for s in 2 3; do
  for v in qv0005 qv002 sp_fine3; do
    n=bcprv_${v}_s$s
    if [ ! -f checkpoints/$n/done.json ]; then
      echo "$(date -Is) start $n" >> $Q
      $PY train_branch.py --branch bcpr --seed $s --name $n --dataroot $DATA/ \
        --val_dir $DATA/val/stable_diffusion_v_1_4 --classes stable_diffusion_v_1_4 --batch_size 64 \
        --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive --num_threads 8 ${V[$v]} \
        > $W/logs/train_$n.log 2>&1
      echo "$(date -Is) done $n rc=$?" >> $Q
    fi
  done
  M=""
  for v in qv0005 qv002 sp_fine3; do M="$M --model bcpr:bcprv_${v}_s$s:checkpoints/bcprv_${v}_s$s/model_last.pth"; done
  mkdir -p logits/r2_variants3_s$s
  $PY dump_logits.py --test_root $DATA/test --cap 800 $M --out_dir logits/r2_variants3_s$s > $W/logs/eval_s$s.log 2>&1
  echo "$(date -Is) eval s$s rc=$?" >> $Q
done
echo "$(date -Is) ALL DONE" >> $Q
