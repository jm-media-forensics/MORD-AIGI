#!/bin/bash
# R1-10: BCPR design sensitivity in the format-matched (V1, aggressive) setting.
# BCPR branch only, seed 1, same recipe as bcpr_encv1agg_s1..s3 (the default configuration, which
# serves as the reference with its seed spread). Variants:
#   q_v in {0.005, 0.02, 0.05} and no basis quantization (q_v -> 0)
#   sigma' = [0.2,0.05,0.025] (equal effective step on all components) and [0.2,0.05,0.1] (third finer)
#   image-level PCA basis, fixed global color basis (results/bcpr_fixed_V.json)
# Then dumps logits on the V1 pool and writes results/bcpr_variants.md.
# Usage: cd ~/reviewcode && setsid nohup bash run_bcpr_variants.sh > logs/run_bcpr_variants.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/encctrl/v1
C=$HOME/reviewcode/checkpoints
ts() { date '+%F %T'; }
COMMON="--classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive --num_threads 8"

declare -A V
V[qv0005]="--bcpr_qv 0.005"
V[qv002]="--bcpr_qv 0.02"
V[qv005]="--bcpr_qv 0.05"
V[noqv]="--bcpr_no_quant_v"
V[sp_equal]="--bcpr_sigma_p 0.2 0.05 0.025"
V[sp_fine3]="--bcpr_sigma_p 0.2 0.05 0.1"
V[pca_image]="--bcpr_basis image"
V[pca_fixed]="--bcpr_basis fixed --bcpr_fixed_V results/bcpr_fixed_V.json"
ORDER="qv0005 qv002 qv005 noqv sp_equal sp_fine3 pca_image pca_fixed"

for v in $ORDER; do
  n=bcprv_${v}_s1
  if [ ! -f $C/$n/done.json ]; then
    echo "$(ts) train $n"
    $PY train_branch.py --branch bcpr --seed 1 --name $n --dataroot $DATA/ \
      --val_dir $DATA/val/stable_diffusion_v_1_4 $COMMON ${V[$v]} > logs/$n.log 2>&1
  fi
done

echo "$(ts) eval"
M=""
for v in $ORDER; do M="$M --model bcpr:bcprv_${v}:$C/bcprv_${v}_s1/model_last.pth"; done
$PY dump_logits.py --test_root $DATA/test --cap 800 $M --out_dir logits/encctrl_v1_aggr > logs/bcprv_eval.log 2>&1
$PY bcpr_variant_summary.py --variants $ORDER > results/bcpr_variants.md 2> logs/bcprv_summary.err
cat results/bcpr_variants.md
echo "$(ts) variants done"
