#!/bin/bash
# R1-8 (extended): composed perturbation chains in the format-matched aggressive control, all three
# seeds, all methods (BCPR, PiD, MORD, NPR, FreqNet, UnivFD). The chain set was fixed before any of
# the new chains were evaluated: the four original JPEG-terminated chains, the fourth chain without
# its final JPEG, a stronger chain without JPEG, and a chain ending with high-quality JPEG.
# Waits for run_freqnet.sh. Output: results/composed_v1_aggr3.md
# Usage: cd ~/reviewcode && setsid nohup bash run_composed3.sh > logs/run_composed3.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
V1=/mnt/data/reviewcode_data/encctrl/v1
C=$HOME/reviewcode/checkpoints
L=logits/composed_v1_aggr3
ts() { date '+%F %T'; }
COMP="resize_0.5+jpeg_75,blur_1.0+jpeg_75,resize_0.7+jpeg_85,blur_0.5+resize_0.7+jpeg_85,blur_0.5+resize_0.7,resize_0.5+blur_1.0,resize_0.7+jpeg_95"

# FreqNet: seeds 1-2 only (seed 3 was stopped at epoch 39 at the user's request).
echo "$(ts) waiting for the FreqNet seed 1-2 evaluation (dump_logits) to finish"
while pgrep -f "freqnet_encv1agg_s1:" > /dev/null; do sleep 60; done

M=""
for s in 1 2 3; do
  M="$M --model bcpr:bcpr_s$s:$C/bcpr_encv1agg_s$s/model_last.pth --model pid:pid_s$s:$C/pid_encv1agg_s$s/model_last.pth"
  M="$M --model univfd:univfd_s$s:$C/univfd_encv1agg_s$s/fc_best.pth"
done
for s in 1 2; do M="$M --model freqnet:freqnet_s$s:$C/freqnet_encv1agg_s$s/model_epoch_last.pth"; done
M="$M --model npr:npr_s1:$C/npr_encv1agg/model_epoch_last.pth --model npr:npr_s2:$C/npr_encv1agg_s2/model_epoch_last.pth"
M="$M --model npr:npr_s3:$C/npr_encv1agg_s3/model_epoch_last.pth"
echo "$(ts) eval"
# batch 16: FreqNet's full-resolution FFT layers plus three UnivFD models do not fit 12 GB at batch 64
$PY dump_logits.py --test_root $V1/test --cap 800 --batch_size 16 --conditions clean,$COMP $M --out_dir $L > logs/composed3_eval.log 2>&1
[ -f $L/bcpr_s1.npz ] || { echo "$(ts) eval FAILED"; tail -3 logs/composed3_eval.log; exit 1; }

$PY composed_table.py --dir $L --conditions clean,$COMP \
  --method "BCPR=bcpr_s1,bcpr_s2,bcpr_s3" --method "PiD=pid_s1,pid_s2,pid_s3" \
  --method "MORD=bcpr_s1+pid_s1,bcpr_s2+pid_s2,bcpr_s3+pid_s3" \
  --method "NPR=npr_s1,npr_s2,npr_s3" --method "FreqNet=freqnet_s1,freqnet_s2" \
  --method "UnivFD=univfd_s1,univfd_s2,univfd_s3" --gain MORD=BCPR,PiD \
  > results/composed_v1_aggr3.md 2> logs/composed3_table.err
cat results/composed_v1_aggr3.md
echo "$(ts) composed3 done"
