#!/bin/bash
# Final batch (2026-10-21):
#   F1 Table 4 (GenImage standard protocol) and WildRF table with bootstrap CIs   (R1-3)
#   F2 per-condition / per-generator complementarity over seeds                   (R1-9)
#   F3 UnivFD on V1 with the aggressive preset, 3 seeds, evaluated on the V1 pool  (R1-7)
# Usage: cd ~/reviewcode && setsid nohup bash run_final.sh > logs/run_final.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
NC=~/workspace/NPR-DeepfakeDetection-main2/checkpoints
V1=/mnt/data/reviewcode_data/encctrl/v1
ts() { date '+%F %T'; }

echo "$(ts) F1 Table 4 + WildRF CIs"
$PY ufd_ci.py --ckpt $NC/stable_diffusion_v_1_42026_01_02_16_03_27new/model_epoch_last.pth --tag table4 \
  --sets genimage --out_dir results/ufd_ci > logs/f1_table4.log 2>&1
$PY ufd_ci.py --ckpt $NC/wild/model_epoch_91.pth --tag wildrf_ep91 --sets wildrf --out_dir results/ufd_ci > logs/f1_wildrf91.log 2>&1
$PY ufd_ci.py --ckpt $NC/wild/model_epoch_99.pth --tag wildrf_last --sets wildrf --out_dir results/ufd_ci > logs/f1_wildrf99.log 2>&1

echo "$(ts) F2 complementarity"
$PY comp_stats.py --dir logits/encctrl_v1_aggr --run bcpr_encv1agg:pid_encv1agg \
  --run bcpr_encv1agg_s2:pid_encv1agg_s2 --run bcpr_encv1agg_s3:pid_encv1agg_s3 --out results/comp_v1_aggr.md > logs/f2_comp_aggr.log 2>&1
$PY comp_stats.py --dir logits/encctrl_v1 --run bcpr_encv1:pid_encv1 \
  --run bcpr_encv1_s2:pid_encv1_s2 --run bcpr_encv1_s3:pid_encv1_s3 --out results/comp_v1_mild.md > logs/f2_comp_mild.log 2>&1

echo "$(ts) F3 UnivFD aggressive"
for s in 1 2 3; do
  n=univfd_encv1agg_s$s
  if [ ! -f $C/$n/fc_last.pth ]; then
    echo "$(ts) train $n"
    $PY train_univfd_aggr.py --aug aggressive --seed $s --data_root $V1 --test_split none \
      --batch_size 64 --lr 1e-3 --epochs 100 --patience 5 --num_workers 8 --output_dir $C/$n > logs/$n.log 2>&1
  fi
done
M=""
for s in 1 2 3; do M="$M --model univfd:univfd_encv1agg_s$s:$C/univfd_encv1agg_s$s/fc_best.pth"; done
$PY dump_logits.py --test_root $V1/test --cap 800 $M --out_dir logits/encctrl_v1_aggr > logs/f3_univfd_eval.log 2>&1
$PY seed_summary.py --dir logits/encctrl_v1_aggr --run s1:bcpr_encv1agg:pid_encv1agg:univfd_encv1agg_s1 \
  --run s2:bcpr_encv1agg_s2:pid_encv1agg_s2:univfd_encv1agg_s2 --run s3:bcpr_encv1agg_s3:pid_encv1agg_s3:univfd_encv1agg_s3 \
  --out results/seeds_v1_aggr_vs_univfd.md > logs/f3_univfd_summary.log 2>&1
echo "$(ts) final batch done"
