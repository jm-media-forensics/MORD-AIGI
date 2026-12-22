#!/bin/bash
# q ablation (Table 16) with final-epoch checkpoints (downloaded from AutoDL storage into
# /mnt/data/reviewcode_data/q_last/<dir>/model_epoch_last.pth), evaluated on UFD with the matching q.
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
Q=/mnt/data/reviewcode_data/q_last
mkdir -p results/q_last
for spec in 0.006:0.006 qtimes2:0.012 qtimes3:0.018 0.006times5:0.03; do
  d=${spec%%:*}; q=${spec##*:}
  [ -f $Q/$d/model_epoch_last.pth ] || { echo "skip $d (not downloaded)"; continue; }
  [ -f results/q_last/$d.md ] || $PY ufd_ci.py --ckpt $Q/$d/model_epoch_last.pth --bcpr_q $q --tag $d --sets ufd \
    --bootstrap 200 --out_dir results/q_last > logs/q_last_$d.log 2>&1
  echo "q=$q ($d) $(grep '^| BCPR' results/q_last/$d.md)"
done
