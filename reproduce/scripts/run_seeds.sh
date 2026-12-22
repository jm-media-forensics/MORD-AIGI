#!/bin/bash
# Checklist 2.3: separately trained BCPR and PiD branches, seeds 1-3 (6 runs).
# Runs one after another (a BCPR run alone needs ~8.3 GB of the 12 GB GPU), ordered so
# each seed's pair finishes together: bcpr_s1, pid_s1, bcpr_s2, pid_s2, bcpr_s3, pid_s3.
# Finished runs (done.json present) are skipped, so the script can simply be restarted.
# Usage: cd ~/reviewcode && setsid nohup bash run_seeds.sh > logs/run_seeds.log 2>&1 &
cd ~/reviewcode
mkdir -p logs
PY=~/anaconda3/envs/npr/bin/python
COMMON="--dataroot $HOME/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out/ \
  --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 \
  --cropSize 224 --aug_preset mild --num_threads 8"

for s in 1 2 3; do
  for b in bcpr pid; do
    if [ -f checkpoints/${b}_s${s}/done.json ]; then echo "skip ${b}_s${s} (done)"; continue; fi
    echo "$(date '+%F %T') start ${b}_s${s}"
    $PY train_branch.py --branch $b --seed $s --name ${b}_s${s} $COMMON > logs/${b}_s${s}.log 2>&1
    rc=$?
    echo "$(date '+%F %T') end ${b}_s${s} (exit $rc)"
  done
done
echo "$(date '+%F %T') all done"
