#!/bin/bash
# R1-5 eigensolver sensitivity (eig_stability.py) on UFD + Self-Synthesis with the paper checkpoint.
# Usage: cd ~/reviewcode && setsid nohup bash run_eig.sh > logs/run_eig.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
CK=~/workspace/NPR-DeepfakeDetection-main2/checkpoints/4class-resnet-car-cat-chair-horse-usetwomodelbig0.13New/model_epoch_last.pth
for m in flip fp64 jitter; do
  echo "$(date '+%F %T') $m"
  $PY eig_stability.py --mode $m --ckpt $CK --tag eig_$m --bootstrap 200 --out_dir results/eig_last > logs/eig_last_$m.log 2>&1
  grep -E "^\[|^\| (BCPR|PiD|MORD) " logs/eig_last_$m.log results/eig_last/eig_$m.md 2>/dev/null | tail -12
done
echo "$(date '+%F %T') eig_last done"
