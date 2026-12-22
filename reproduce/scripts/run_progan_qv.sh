#!/bin/bash
# q_v ablation under the original clean protocol (Table 17 setting): BCPR-only ProGAN training for
# q_v in {0.005, 0.02, 0.05}; q_v = 0.01 is the paper checkpoint and "no basis quantization" is the
# existing w/o-quantize-V ablation. Each model is evaluated on UniversalFakeDetect (BCPR row).
# Usage: cd ~/reviewcode && setsid nohup bash run_progan_qv.sh > logs/run_progan_qv.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
NC=~/workspace/NPR-DeepfakeDetection-main2/checkpoints
PAPER=$NC/4class-resnet-car-cat-chair-horse-usetwomodelbig0.13New/model_mord_merged.pth
DATA=~/workspace/NPR-DeepfakeDetection-main2/datasets/ForenSynths_train_val
ts() { date '+%F %T'; }

for v in 0.005 0.02 0.05; do
  n=progan_bcpr_qv${v/./}
  if [ ! -f $C/$n/done.json ]; then
    echo "$(ts) train $n"
    $PY train_progan_bcpr.py --bcpr_qv $v --name $n --dataroot $DATA --classes car,cat,chair,horse \
      --batch_size 64 --delr_freq 10 --lr 0.0004 --niter 50 --checkpoints_dir $C > logs/$n.log 2>&1
    [ -f $C/$n/done.json ] || { echo "$(ts) $n FAILED"; tail -3 logs/$n.log; exit 1; }
  fi
  echo "$(ts) eval $n"
  $PY ufd_ci.py --ckpt $C/$n/model_last.pth --pid_ckpt $PAPER --tag $n --sets ufd --bootstrap 200 \
    --out_dir results/progan_qv > logs/${n}_eval.log 2>&1
done
echo "q_v | UFD BCPR mAcc [CI] | mAP [CI]"
echo "0.01 (paper ckpt) | $(grep '^| BCPR' results/ufd_ci/merged.md | head -1)"
for v in 0.005 0.02 0.05; do n=progan_bcpr_qv${v/./}; echo "$v | $(grep '^| BCPR' results/progan_qv/$n.md)"; done
echo "$(ts) progan qv done"
