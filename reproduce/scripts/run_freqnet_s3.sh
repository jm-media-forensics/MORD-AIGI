#!/bin/bash
# FreqNet seed 3, retrained from scratch: the earlier seed-3 run was stopped at epoch 39 and kept no
# optimizer state, so it is moved aside and not resumed. Same arguments as run_freqnet.sh. Then the
# format-matched pool and the composed chains are evaluated for seed 3 only (seeds 1-2 logits exist)
# and both tables are regenerated with three FreqNet seeds into new files.
# Usage: cd ~/reviewcode && setsid nohup bash run_freqnet_s3.sh > logs/run_freqnet_s3.log 2>&1 &
set -e
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
V1=/mnt/data/reviewcode_data/encctrl/v1
C=$HOME/reviewcode/checkpoints
n=freqnet_encv1agg_s3
ts() { date '+%F %T'; }

if [ -d $C/$n ] && ! grep -q "Done." logs/$n.log 2>/dev/null; then
  mv $C/$n $C/${n}_stopped_ep39
  mv logs/$n.log logs/${n}_stopped_ep39.log
  echo "$(ts) moved the stopped run to ${n}_stopped_ep39"
fi
if ! grep -q "Done." logs/$n.log 2>/dev/null; then
  echo "$(ts) train $n"
  $PY train_freqnet_seed.py --seed 3 --name $n --dataroot $V1/ --classes stable_diffusion_v_1_4 \
    --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive --checkpoints_dir $C --accum 2 > logs/$n.log 2>&1
  grep -q "Done." logs/$n.log || { echo "$(ts) $n FAILED"; tail -3 logs/$n.log; exit 1; }
fi

echo "$(ts) eval format-matched pool"
$PY dump_logits.py --test_root $V1/test --cap 800 --model freqnet:$n:$C/$n/model_epoch_last.pth \
  --out_dir logits/encctrl_v1_aggr > logs/freqnet_eval_s3.log 2>&1
L=logits/encctrl_v1_aggr
$PY method_family_table.py --dir $L \
  --method "PiD=pid_encv1agg,pid_encv1agg_s2,pid_encv1agg_s3" \
  --method "BCPR=bcpr_encv1agg,bcpr_encv1agg_s2,bcpr_encv1agg_s3" \
  --method "NPR=npr_encv1agg,npr_encv1agg_s2,npr_encv1agg_s3" \
  --method "FreqNet=freqnet_encv1agg_s1,freqnet_encv1agg_s2,freqnet_encv1agg_s3" \
  --method "UnivFD=univfd_encv1agg_s1,univfd_encv1agg_s2,univfd_encv1agg_s3" \
  --method "MORD=bcpr_encv1agg+pid_encv1agg,bcpr_encv1agg_s2+pid_encv1agg_s2,bcpr_encv1agg_s3+pid_encv1agg_s3" \
  > results/format_control_freqnet_s123.md

echo "$(ts) eval composed chains"
COMP="resize_0.5+jpeg_75,blur_1.0+jpeg_75,resize_0.7+jpeg_85,blur_0.5+resize_0.7+jpeg_85,blur_0.5+resize_0.7,resize_0.5+blur_1.0,resize_0.7+jpeg_95"
L=logits/composed_v1_aggr3
$PY dump_logits.py --test_root $V1/test --cap 800 --batch_size 16 --conditions clean,$COMP \
  --model freqnet:freqnet_s3:$C/$n/model_epoch_last.pth --out_dir $L > logs/composed3_freqnet_s3.log 2>&1
$PY composed_table.py --dir $L --conditions clean,$COMP \
  --method "BCPR=bcpr_s1,bcpr_s2,bcpr_s3" --method "PiD=pid_s1,pid_s2,pid_s3" \
  --method "MORD=bcpr_s1+pid_s1,bcpr_s2+pid_s2,bcpr_s3+pid_s3" \
  --method "NPR=npr_s1,npr_s2,npr_s3" --method "FreqNet=freqnet_s1,freqnet_s2,freqnet_s3" \
  --method "UnivFD=univfd_s1,univfd_s2,univfd_s3" --gain MORD=BCPR,PiD \
  > results/composed_v1_aggr3_freqnet3.md
cat results/format_control_freqnet_s123.md
cat results/composed_v1_aggr3_freqnet3.md
echo "$(ts) freqnet s3 done"
