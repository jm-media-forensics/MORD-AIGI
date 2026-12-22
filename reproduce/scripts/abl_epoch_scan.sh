#!/bin/bash
# Per-checkpoint UFD evaluation of the retrained component-ablation runs (and the q_v=0.02 run
# with the same recipe, as reference), to see whether their drop is checkpoint noise.
# Usage: cd ~/reviewcode && setsid nohup bash abl_epoch_scan.sh > logs/abl_epoch_scan.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
PAPER=~/workspace/NPR-DeepfakeDetection-main2/checkpoints/4class-resnet-car-cat-chair-horse-usetwomodelbig0.13New/model_mord_merged.pth
OUT=results/ablation_epoch_scan
mkdir -p $OUT
for n in progan_bcpr_norescale progan_bcpr_noquantcoef progan_bcpr_qv002; do
  for e in 9 19 29 39 last; do
    f=$C/$n/model_epoch_$e.pth; [ $e = last ] && f=$C/$n/model_last.pth
    [ -f $f ] || continue
    [ -f $OUT/${n}_e$e.md ] && continue
    $PY ufd_ci.py --ckpt $f --pid_ckpt $PAPER --tag ${n}_e$e --sets ufd --bootstrap 1 --out_dir $OUT > logs/abl_scan_${n}_e$e.log 2>&1
    echo "$(date '+%F %T') $n e$e $(grep '^| BCPR' $OUT/${n}_e$e.md)"
  done
done
echo "$(date '+%F %T') scan done"
