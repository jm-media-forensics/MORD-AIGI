#!/bin/bash
# Retrains the four UFD ablation runs that lack a 50-epoch final checkpoint, under the protocol of
# run_progan_qv.sh (BCPR-only ProGAN training, seed 100, 50 epochs, final epoch):
#   w/o coefficient quantization, w/o variance re-scaling (component ablation),
#   k=2 and k=16 (block-size ablation; the original runs had 40 epochs).
# Each model is evaluated on UniversalFakeDetect (BCPR row). Results: results/ablation_retrain/.
# Usage: cd ~/reviewcode && setsid nohup bash run_ablation_retrain.sh > logs/run_ablation_retrain.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
NC=~/workspace/NPR-DeepfakeDetection-main2/checkpoints
PAPER=$NC/4class-resnet-car-cat-chair-horse-usetwomodelbig0.13New/model_mord_merged.pth
DATA=~/workspace/NPR-DeepfakeDetection-main2/datasets/ForenSynths_train_val
ts() { date '+%F %T'; }
mkdir -p results/ablation_retrain logs

for spec in "progan_bcpr_noquantcoef:--bcpr_no_quant_coef" "progan_bcpr_norescale:--bcpr_no_rescale" \
            "progan_bcpr_k2:--bcpr_block 2" "progan_bcpr_k16:--bcpr_block 16"; do
  n=${spec%%:*}; flags=${spec#*:}
  if [ ! -f $C/$n/done.json ]; then
    echo "$(ts) train $n ($flags)"
    $PY train_progan_bcpr.py $flags --name $n --dataroot $DATA --classes car,cat,chair,horse \
      --batch_size 64 --delr_freq 10 --lr 0.0004 --niter 50 --checkpoints_dir $C > logs/$n.log 2>&1
    [ -f $C/$n/done.json ] || { echo "$(ts) $n FAILED"; tail -3 logs/$n.log; continue; }
  fi
  echo "$(ts) eval $n"
  $PY ufd_ci.py --ckpt $C/$n/model_last.pth --pid_ckpt $PAPER --tag $n --sets ufd --bootstrap 200 \
    --out_dir results/ablation_retrain > logs/${n}_eval.log 2>&1
  echo "$(ts) $n $(grep '^| BCPR' results/ablation_retrain/$n.md)"
done
echo "$(ts) ablation retrain done"
