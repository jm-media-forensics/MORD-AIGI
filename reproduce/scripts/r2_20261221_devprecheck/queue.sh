#!/bin/bash
# Pre-registered extension (see PREREG.md): six alternatives x seeds 2,3, same settings as EXP-12.
cd ~/reviewcode
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
SYM=/mnt/data/reviewcode_data/r2_sym256_qtable
D=r2_20261221_devprecheck
declare -A F=([k2]="--bcpr_block 2" [k8]="--bcpr_block 8" [q012]="--bcpr_q 0.012" [q048]="--bcpr_q 0.048" [qv005]="--bcpr_qv 0.005" [qv05]="--bcpr_qv 0.05")
mkdir -p $D/logs
for s in 2 3; do for c in k2 k8 q012 q048 qv005 qv05; do
  n=r2_dev_${c}_bcpr_s$s
  [ -f checkpoints/$n/done.json ] && continue
  echo "$(date -Is) start $n" >> $D/queue_log.txt
  $PY r2_20261215/train_branch_resumable.py --branch bcpr --seed $s --name $n --dataroot $SYM \
    --val_dir $SYM/val/stable_diffusion_v_1_4 --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 \
    --niter 50 --cropSize 224 --aug_preset aggressive --num_threads 8 --save_every 0 ${F[$c]} > $D/logs/train_$n.log 2>&1
  echo "$(date -Is) done $n rc=$?" >> $D/queue_log.txt
done; done
M=""
for s in 2 3; do for c in k2 k8 q012 q048 qv005 qv05; do M="$M --model bcpr:dev_${c}_s$s:checkpoints/r2_dev_${c}_bcpr_s$s/model_last.pth"; done; done
$PY r2_20261215/eval_symmetric_baselines.py --test_root /mnt/data/reviewcode_data/r2_generator_development/dev --cap 0 \
  --batch_size 16 --num_workers 4 --out_dir $D/logits --conditions clean $M > $D/logs/eval_candidates.log 2>&1
echo "$(date -Is) ALL DONE rc=$?" >> $D/queue_log.txt
