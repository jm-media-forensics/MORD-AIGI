#!/bin/bash
# V1 (JPEG-matched) data, native-resolution pipeline (no Resize(256,256) in training or
# testing) for BCPR, PiD (seed 1) and NPR (seed 100, as npr_encv1). Then evaluation on the
# V1 pool with the same native-resolution preprocessing, and a summary.
# Usage: cd ~/reviewcode && setsid nohup bash run_v1_noresize.sh > logs/run_v1_noresize.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/encctrl/v1
C=$HOME/reviewcode/checkpoints
ts() { date '+%F %T'; }
COMMON="--classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset mild --num_threads 8"

for b in bcpr pid; do
  n=${b}_encv1nr_s1
  if [ ! -f $C/$n/done.json ]; then
    echo "$(ts) train $n"
    $PY train_branch.py --branch $b --seed 1 --name $n --dataroot $DATA/ --no_resize \
      --val_dir $DATA/val/stable_diffusion_v_1_4 $COMMON > logs/$n.log 2>&1
  fi
done
n=npr_encv1nr
if [ ! -f $C/$n/model_epoch_last.pth ]; then
  echo "$(ts) train $n"
  $PY train_npr_seed.py --seed 100 --no_resize --name $n --dataroot $DATA/ --classes stable_diffusion_v_1_4 \
    --lr 0.0004 --niter 50 --cropSize 224 --aug_preset mild --checkpoints_dir $C > logs/$n.log 2>&1
fi

echo "$(ts) eval"
L=logits/encctrl_v1_noresize
$PY dump_logits.py --test_root $DATA/test --cap 800 --no_resize \
  --model bcpr:bcpr_encv1nr:$C/bcpr_encv1nr_s1/model_last.pth \
  --model pid:pid_encv1nr:$C/pid_encv1nr_s1/model_last.pth \
  --model npr:npr_encv1nr:$C/npr_encv1nr/model_epoch_last.pth \
  --out_dir $L > logs/v1_noresize_eval.log 2>&1
$PY seed_summary.py --dir $L --run nr_s1:bcpr_encv1nr:pid_encv1nr:npr_encv1nr \
  --out results/v1_noresize_summary.md > logs/v1_noresize_summary.log 2>&1
$PY fuse_pairs.py --npz $L/bcpr_encv1nr.npz $L/pid_encv1nr.npz $L/npr_encv1nr.npz \
  --pair bcpr_encv1nr+pid_encv1nr --pair pid_encv1nr+npr_encv1nr --pair bcpr_encv1nr+npr_encv1nr \
  --out results/v1_noresize_pairs > logs/v1_noresize_fuse.log 2>&1
echo "$(ts) all done"
