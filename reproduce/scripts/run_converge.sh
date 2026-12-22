#!/bin/bash
# Convergence check for the format-matched aggressive control: BCPR, PiD (seed 1) and NPR (seed 100,
# as npr_encv1agg) trained for 100 instead of 50 epochs with otherwise identical settings
# (the lr schedule simply continues: x0.9 every 10 epochs). Evaluated on the same V1 pool and
# compared with the 50-epoch runs. Sequential (BCPR alone needs ~9 GB).
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/encctrl/v1
C=$HOME/reviewcode/checkpoints
L=logits/encctrl_v1_aggr
ts() { date '+%F %T'; }
COMMON="--classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 100 --cropSize 224 --aug_preset aggressive --num_threads 8"
for b in bcpr pid; do
  n=${b}_encv1agg_s1_e100
  if [ ! -f $C/$n/done.json ]; then
    echo "$(ts) train $n"
    $PY train_branch.py --branch $b --seed 1 --name $n --dataroot $DATA/ --val_dir $DATA/val/stable_diffusion_v_1_4 $COMMON > logs/$n.log 2>&1
    [ -f $C/$n/done.json ] || { echo "$(ts) $n FAILED"; exit 1; }
  fi
done
n=npr_encv1agg_e100
if [ ! -f $C/$n/model_epoch_last.pth ] || ! grep -q "Done." logs/$n.log; then
  echo "$(ts) train $n"
  $PY train_npr_seed.py --seed 100 --name $n --dataroot $DATA/ --classes stable_diffusion_v_1_4 \
    --lr 0.0004 --niter 100 --cropSize 224 --aug_preset aggressive --checkpoints_dir $C > logs/$n.log 2>&1
  grep -q "Done." logs/$n.log || { echo "$(ts) $n FAILED"; exit 1; }
fi
echo "$(ts) eval"
$PY dump_logits.py --test_root $DATA/test --cap 800 \
  --model bcpr:bcpr_encv1agg_e100:$C/bcpr_encv1agg_s1_e100/model_last.pth \
  --model pid:pid_encv1agg_e100:$C/pid_encv1agg_s1_e100/model_last.pth \
  --model npr:npr_encv1agg_e100:$C/npr_encv1agg_e100/model_epoch_last.pth \
  --out_dir $L > logs/converge_eval.log 2>&1
$PY method_family_table.py --dir $L \
  --method "BCPR-50=bcpr_encv1agg" --method "BCPR-100=bcpr_encv1agg_e100" \
  --method "PiD-50=pid_encv1agg" --method "PiD-100=pid_encv1agg_e100" \
  --method "MORD-50=bcpr_encv1agg+pid_encv1agg" --method "MORD-100=bcpr_encv1agg_e100+pid_encv1agg_e100" \
  --method "NPR-50=npr_encv1agg" --method "NPR-100=npr_encv1agg_e100" > results/converge_v1_aggr.md 2> logs/converge_table.err
cat results/converge_v1_aggr.md | head -12
echo "$(ts) converge done"
