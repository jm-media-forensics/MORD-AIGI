#!/bin/bash
# R1-7: FreqNet (AAAI 2024, official network) under the format-matched aggressive protocol, trained
# exactly like NPR (train_npr_paired.py pipeline) with seeds 1-3, evaluated on the same V1 pool, and
# summarized next to MORD / PiD / BCPR / NPR / UnivFD (results/format_control_with_freqnet.md).
# Waits for run_bcpr_variants.sh to finish first (single GPU).
# Usage: cd ~/reviewcode && setsid nohup bash run_freqnet.sh > logs/run_freqnet.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/encctrl/v1
C=$HOME/reviewcode/checkpoints
ts() { date '+%F %T'; }

echo "$(ts) waiting for run_bcpr_variants.sh"
while ! grep -q "variants done" logs/run_bcpr_variants.log 2>/dev/null; do sleep 120; done

for s in 1 2 3; do
  n=freqnet_encv1agg_s$s
  if [ ! -f $C/$n/model_epoch_last.pth ] || ! grep -q "Done." logs/$n.log 2>/dev/null; then
    echo "$(ts) train $n"
    $PY train_freqnet_seed.py --seed $s --name $n --dataroot $DATA/ --classes stable_diffusion_v_1_4 \
      --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive --checkpoints_dir $C --accum 2 > logs/$n.log 2>&1
    if ! grep -q "Done." logs/$n.log; then echo "$(ts) $n FAILED"; tail -3 logs/$n.log; exit 1; fi
  fi
done

echo "$(ts) eval"
M=""
for s in 1 2 3; do M="$M --model freqnet:freqnet_encv1agg_s$s:$C/freqnet_encv1agg_s$s/model_epoch_last.pth"; done
$PY dump_logits.py --test_root $DATA/test --cap 800 $M --out_dir logits/encctrl_v1_aggr > logs/freqnet_eval.log 2>&1

L=logits/encctrl_v1_aggr
$PY method_family_table.py --dir $L \
  --method "PiD=pid_encv1agg,pid_encv1agg_s2,pid_encv1agg_s3" \
  --method "BCPR=bcpr_encv1agg,bcpr_encv1agg_s2,bcpr_encv1agg_s3" \
  --method "NPR=npr_encv1agg,npr_encv1agg_s2,npr_encv1agg_s3" \
  --method "FreqNet=freqnet_encv1agg_s1,freqnet_encv1agg_s2,freqnet_encv1agg_s3" \
  --method "UnivFD=univfd_encv1agg_s1,univfd_encv1agg_s2,univfd_encv1agg_s3" \
  --method "MORD=bcpr_encv1agg+pid_encv1agg,bcpr_encv1agg_s2+pid_encv1agg_s2,bcpr_encv1agg_s3+pid_encv1agg_s3" \
  > results/format_control_with_freqnet.md 2> logs/freqnet_summary.err
cat results/format_control_with_freqnet.md
echo "$(ts) freqnet done"
