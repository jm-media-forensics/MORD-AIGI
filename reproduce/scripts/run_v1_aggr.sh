#!/bin/bash
# V1 (JPEG-matched) data, original preprocessing (with Resize), training augmentation =
# the existing "aggressive" preset (JPEG QF30-100 p0.7, blur sigma 0-3 p0.5, resize 0.4-1.6
# p0.5, noise sigma 0-0.04 p0.2), identical in MORD's robust_augment.py and NPR's script.
# BCPR, PiD (seed 1) and NPR (seed 100), then evaluation on the V1 pool and a summary.
# Usage: cd ~/reviewcode && setsid nohup bash run_v1_aggr.sh > logs/run_v1_aggr.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/encctrl/v1
C=$HOME/reviewcode/checkpoints
ts() { date '+%F %T'; }
COMMON="--classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive --num_threads 8"

for b in bcpr pid; do
  n=${b}_encv1agg_s1
  if [ ! -f $C/$n/done.json ]; then
    echo "$(ts) train $n"
    $PY train_branch.py --branch $b --seed 1 --name $n --dataroot $DATA/ \
      --val_dir $DATA/val/stable_diffusion_v_1_4 $COMMON > logs/$n.log 2>&1
  fi
done
n=npr_encv1agg
if [ ! -f $C/$n/model_epoch_last.pth ]; then
  echo "$(ts) train $n"
  $PY train_npr_seed.py --seed 100 --name $n --dataroot $DATA/ --classes stable_diffusion_v_1_4 \
    --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive --checkpoints_dir $C > logs/$n.log 2>&1
fi

echo "$(ts) eval"
L=logits/encctrl_v1_aggr
$PY dump_logits.py --test_root $DATA/test --cap 800 \
  --model bcpr:bcpr_encv1agg:$C/bcpr_encv1agg_s1/model_last.pth \
  --model pid:pid_encv1agg:$C/pid_encv1agg_s1/model_last.pth \
  --model npr:npr_encv1agg:$C/npr_encv1agg/model_epoch_last.pth \
  --out_dir $L > logs/v1_aggr_eval.log 2>&1
$PY seed_summary.py --dir $L --run agg_s1:bcpr_encv1agg:pid_encv1agg:npr_encv1agg \
  --out results/v1_aggr_summary.md > logs/v1_aggr_summary.log 2>&1
$PY fuse_pairs.py --npz $L/bcpr_encv1agg.npz $L/pid_encv1agg.npz $L/npr_encv1agg.npz \
  --pair bcpr_encv1agg+pid_encv1agg --pair pid_encv1agg+npr_encv1agg --pair bcpr_encv1agg+npr_encv1agg \
  --out results/v1_aggr_pairs > logs/v1_aggr_fuse.log 2>&1
echo "$(ts) all done"
