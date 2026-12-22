#!/bin/bash
# Inference batch B (no training), run after the seed queue:
#   1. Tables 1-3 with bootstrap CIs: submitted merged checkpoint (BCPR ep44 + PiD ep45) and the
#      fixed-rule checkpoint (last epoch of the same run); merged also with JPEG-matched
#      diffusion fakes in UFD (R1-3, R1-6, R1-2)
#   2. k / q ablation checkpoints on the ProGAN validation split (R2-2)
#   3. latency / throughput (R1-7, minor 9)
#   4. composed perturbations on the V1 pool, mild and aggressive seed-1 models (R1-8)
#   5. calibration + threshold analysis, mild and aggressive seed-1 models (R1-4)
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
RUN=~/workspace/NPR-DeepfakeDetection-main2/checkpoints/4class-resnet-car-cat-chair-horse-usetwomodelbig0.13New
V1=/mnt/data/reviewcode_data/encctrl/v1
ts() { date '+%F %T'; }

echo "$(ts) B1 tables 1-3 + CIs"
$PY ufd_ci.py --ckpt $RUN/model_mord_merged.pth --tag merged --out_dir results/ufd_ci > logs/b1_merged.log 2>&1
$PY ufd_ci.py --ckpt $RUN/model_mord_merged.pth --tag merged --sets ufd --v1_diffusion --out_dir results/ufd_ci > logs/b1_merged_v1diff.log 2>&1
$PY ufd_ci.py --ckpt $RUN/model_epoch_last.pth --tag last_epoch --out_dir results/ufd_ci > logs/b1_last.log 2>&1

echo "$(ts) B2 k/q on validation"
$PY kq_val.py --out results/kq_val.md > logs/b2_kq_val.log 2>&1

echo "$(ts) B3 latency"
$PY latency.py --out results/latency.md > logs/b3_latency.log 2>&1

echo "$(ts) B4 composed perturbations"
COMP="resize_0.5+jpeg_75,blur_1.0+jpeg_75,resize_0.7+jpeg_85,blur_0.5+resize_0.7+jpeg_85"
for P in "mild:encv1:npr_encv1" "aggr:encv1agg:npr_encv1agg"; do
  IFS=: read name tag npr <<< "$P"
  b=$C/bcpr_${tag}_s1/model_last.pth; p=$C/pid_${tag}_s1/model_last.pth; n=$C/${npr}/model_epoch_last.pth
  $PY dump_logits.py --test_root $V1/test --cap 800 --conditions clean,$COMP \
    --model bcpr:bcpr:$b --model pid:pid:$p --model npr:npr:$n --out_dir logits/composed_v1_$name > logs/b4_composed_$name.log 2>&1
  $PY noise_split.py --dir logits/composed_v1_$name --bcpr bcpr --pid pid --base npr --conditions clean,$COMP \
    > results/composed_v1_$name.txt 2>&1
done

echo "$(ts) B5 calibration"
$PY dump_logits.py --test_root $V1/val --cap 800 --conditions clean \
  --model bcpr:bcpr_encv1:$C/bcpr_encv1_s1/model_last.pth --model pid:pid_encv1:$C/pid_encv1_s1/model_last.pth \
  --model npr:npr_encv1:$C/npr_encv1/model_epoch_last.pth \
  --model bcpr:bcpr_encv1agg:$C/bcpr_encv1agg_s1/model_last.pth --model pid:pid_encv1agg:$C/pid_encv1agg_s1/model_last.pth \
  --model npr:npr_encv1agg:$C/npr_encv1agg/model_epoch_last.pth \
  --out_dir logits/v1_val > logs/b5_val_dump.log 2>&1
$PY calib.py --val logits/v1_val --test logits/encctrl_v1 --bcpr bcpr_encv1 --pid pid_encv1 --npr npr_encv1 \
  --out results/calib_v1_mild.md > logs/b5_calib_mild.log 2>&1
$PY calib.py --val logits/v1_val --test logits/encctrl_v1_aggr --bcpr bcpr_encv1agg --pid pid_encv1agg --npr npr_encv1agg \
  --out results/calib_v1_aggr.md > logs/b5_calib_aggr.log 2>&1
echo "$(ts) batch B done"
