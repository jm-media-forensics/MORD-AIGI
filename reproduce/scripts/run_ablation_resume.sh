#!/bin/bash
# Continues the original 40-epoch k=2 and k=16 runs (NPR-main2/checkpoints/blockk=2, blockis16)
# from epoch 39 to epoch 49 (resume_lab_bcpr.py), then evaluates each on UniversalFakeDetect (BCPR row).
# The original checkpoints are copied first and never written. Results: results/ablation_resume/.
# Usage: cd ~/reviewcode && setsid nohup bash run_ablation_resume.sh > logs/run_ablation_resume.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
NC=~/workspace/NPR-DeepfakeDetection-main2/checkpoints
PAPER=$NC/4class-resnet-car-cat-chair-horse-usetwomodelbig0.13New/model_mord_merged.pth
DATA=~/workspace/NPR-DeepfakeDetection-main2/datasets/ForenSynths_train_val
ts() { date '+%F %T'; }
mkdir -p results/ablation_resume logs

for spec in "lab_resume_k2:blockk=2:2" "lab_resume_k16:blockis16:16"; do
  IFS=: read n src k <<< "$spec"
  mkdir -p $C/$n
  [ -f $C/$n/init_epoch_39.pth ] || cp $NC/$src/model_epoch_39.pth $C/$n/init_epoch_39.pth
  if [ ! -f $C/$n/done.json ]; then
    echo "$(ts) resume $n from $src/model_epoch_39.pth (k=$k)"
    $PY resume_lab_bcpr.py --init $C/$n/init_epoch_39.pth --bcpr_block $k --name $n --dataroot $DATA \
      --classes car,cat,chair,horse --batch_size 64 --delr_freq 10 --lr 0.0004 --last_epoch 40 --niter 50 \
      --checkpoints_dir $C > logs/$n.log 2>&1
    [ -f $C/$n/done.json ] || { echo "$(ts) $n FAILED"; tail -5 logs/$n.log; continue; }
  fi
  echo "$(ts) eval $n"
  $PY ufd_ci.py --ckpt $C/$n/model_last.pth --pid_ckpt $PAPER --tag $n --sets ufd --bootstrap 200 \
    --out_dir results/ablation_resume > logs/${n}_eval.log 2>&1
  echo "$(ts) $n $(grep '^| BCPR' results/ablation_resume/$n.md)"
done
echo "$(ts) ablation resume done"
