#!/bin/bash
# V1 + aggressive augmentation, seeds 2 and 3 for BCPR, PiD and NPR (seed-1 runs:
# bcpr/pid_encv1agg_s1, npr_encv1agg). Then evaluation on the V1 pool, a mean +- std
# summary over the three runs, and pairwise fusion incl. same-order controls.
# Finished runs are skipped on restart.
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/encctrl/v1
C=$HOME/reviewcode/checkpoints
ts() { date '+%F %T'; }
COMMON="--classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive --num_threads 8"

for s in 2 3; do
  for b in bcpr pid; do
    n=${b}_encv1agg_s$s
    if [ ! -f $C/$n/done.json ]; then
      echo "$(ts) train $n"
      $PY train_branch.py --branch $b --seed $s --name $n --dataroot $DATA/ \
        --val_dir $DATA/val/stable_diffusion_v_1_4 $COMMON > logs/$n.log 2>&1
    fi
  done
  n=npr_encv1agg_s$s
  if [ ! -f $C/$n/model_epoch_last.pth ]; then
    echo "$(ts) train $n"
    $PY train_npr_seed.py --seed $s --name $n --dataroot $DATA/ --classes stable_diffusion_v_1_4 \
      --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive --checkpoints_dir $C > logs/$n.log 2>&1
  fi
done

echo "$(ts) eval aggressive seeds"
L=logits/encctrl_v1_aggr
M=""
for s in 2 3; do
  M="$M --model bcpr:bcpr_encv1agg_s$s:$C/bcpr_encv1agg_s$s/model_last.pth"
  M="$M --model pid:pid_encv1agg_s$s:$C/pid_encv1agg_s$s/model_last.pth"
  M="$M --model npr:npr_encv1agg_s$s:$C/npr_encv1agg_s$s/model_epoch_last.pth"
done
$PY dump_logits.py --test_root $DATA/test --cap 800 $M --out_dir $L > logs/v1_aggr_seeds_eval.log 2>&1
$PY seed_summary.py --dir $L --run s1:bcpr_encv1agg:pid_encv1agg:npr_encv1agg \
  --run s2:bcpr_encv1agg_s2:pid_encv1agg_s2:npr_encv1agg_s2 --run s3:bcpr_encv1agg_s3:pid_encv1agg_s3:npr_encv1agg_s3 \
  --out results/seeds_v1_aggr.md > logs/v1_aggr_seeds_summary.log 2>&1
$PY fuse_pairs.py --npz $L/bcpr_encv1agg.npz $L/pid_encv1agg.npz $L/npr_encv1agg.npz \
  $L/bcpr_encv1agg_s2.npz $L/pid_encv1agg_s2.npz $L/npr_encv1agg_s2.npz \
  $L/bcpr_encv1agg_s3.npz $L/pid_encv1agg_s3.npz $L/npr_encv1agg_s3.npz \
  --pair bcpr_encv1agg+pid_encv1agg --pair bcpr_encv1agg_s2+pid_encv1agg_s2 --pair bcpr_encv1agg_s3+pid_encv1agg_s3 \
  --pair pid_encv1agg+pid_encv1agg_s2 --pair pid_encv1agg+pid_encv1agg_s3 --pair pid_encv1agg_s2+pid_encv1agg_s3 \
  --pair bcpr_encv1agg+bcpr_encv1agg_s2 --pair bcpr_encv1agg+bcpr_encv1agg_s3 --pair bcpr_encv1agg_s2+bcpr_encv1agg_s3 \
  --pair pid_encv1agg+npr_encv1agg --pair pid_encv1agg_s2+npr_encv1agg_s2 --pair pid_encv1agg_s3+npr_encv1agg_s3 \
  --out results/pairs_v1_aggr_seeds > logs/v1_aggr_seeds_fuse.log 2>&1
echo "$(ts) aggressive seeds done"
