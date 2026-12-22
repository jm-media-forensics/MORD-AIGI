#!/bin/bash
# V1 (JPEG-matched) seeds 2 and 3 for BCPR, PiD and NPR, then evaluation on the V1 pool
# and a mean +- std summary over seeds 1-3 (seed-1 models: bcpr/pid_encv1_s1, npr_encv1).
# Finished runs are skipped on restart.
# Usage: cd ~/reviewcode && setsid nohup bash run_v1_seeds.sh > logs/run_v1_seeds.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/encctrl/v1
C=$HOME/reviewcode/checkpoints
ts() { date '+%F %T'; }
COMMON="--classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset mild --num_threads 8"

for s in 2 3; do
  for b in bcpr pid; do
    n=${b}_encv1_s$s
    if [ ! -f $C/$n/done.json ]; then
      echo "$(ts) train $n"
      $PY train_branch.py --branch $b --seed $s --name $n --dataroot $DATA/ \
        --val_dir $DATA/val/stable_diffusion_v_1_4 $COMMON > logs/$n.log 2>&1
    fi
  done
  n=npr_encv1_s$s
  if [ ! -f $C/$n/model_epoch_last.pth ]; then
    echo "$(ts) train $n"
    $PY train_npr_seed.py --seed $s --name $n --dataroot $DATA/ --classes stable_diffusion_v_1_4 \
      --lr 0.0004 --niter 50 --cropSize 224 --aug_preset mild --checkpoints_dir $C > logs/$n.log 2>&1
  fi
done

echo "$(ts) eval"
M=""
for s in 2 3; do
  M="$M --model bcpr:bcpr_encv1_s$s:$C/bcpr_encv1_s$s/model_last.pth"
  M="$M --model pid:pid_encv1_s$s:$C/pid_encv1_s$s/model_last.pth"
  M="$M --model npr:npr_encv1_s$s:$C/npr_encv1_s$s/model_epoch_last.pth"
done
$PY dump_logits.py --test_root $DATA/test --cap 800 $M --out_dir logits/encctrl_v1 > logs/v1_seeds_eval.log 2>&1

L=logits/encctrl_v1
$PY seed_summary.py --dir $L --run s1:bcpr_encv1:pid_encv1:npr_encv1 \
    --run s2:bcpr_encv1_s2:pid_encv1_s2:npr_encv1_s2 --run s3:bcpr_encv1_s3:pid_encv1_s3:npr_encv1_s3 \
    --out results/seeds_v1.md > logs/v1_seeds_summary.log 2>&1
$PY fuse_pairs.py --npz $L/bcpr_encv1.npz $L/pid_encv1.npz $L/npr_encv1.npz \
    $L/bcpr_encv1_s2.npz $L/pid_encv1_s2.npz $L/npr_encv1_s2.npz \
    $L/bcpr_encv1_s3.npz $L/pid_encv1_s3.npz $L/npr_encv1_s3.npz \
    --pair bcpr_encv1+pid_encv1 --pair bcpr_encv1_s2+pid_encv1_s2 --pair bcpr_encv1_s3+pid_encv1_s3 \
    --pair pid_encv1+pid_encv1_s2 --pair pid_encv1+pid_encv1_s3 --pair pid_encv1_s2+pid_encv1_s3 \
    --pair bcpr_encv1+bcpr_encv1_s2 --pair bcpr_encv1+bcpr_encv1_s3 --pair bcpr_encv1_s2+bcpr_encv1_s3 \
    --pair pid_encv1+npr_encv1 --pair pid_encv1_s2+npr_encv1_s2 --pair pid_encv1_s3+npr_encv1_s3 \
    --out results/pairs_v1_seeds > logs/v1_seeds_fuse.log 2>&1
echo "$(ts) all done"
