#!/bin/bash
# Seed-100 separately trained ProGAN branches (trained by the user on another machine, same recipe as
# seeds 1-3): evaluate on UFD and Self-Synthesis with the same call as run_progan_independent.sh.
# Usage: cd ~/reviewcode && setsid nohup bash run_s100_eval.sh > logs/run_s100_eval.log 2>&1 &
set -e
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
echo "$(date '+%F %T') evaluate seed 100 on UFD and Self-Synthesis"
$PY ufd_ci.py --ckpt $C/progan_bcpr_s100/model_last.pth --pid_ckpt $C/progan_pid_s100/model_last.pth \
  --tag independent_s100 --sets ufd,selfsyn --bootstrap 500 \
  --out_dir results/progan_independent > logs/progan_independent_s100_eval.log 2>&1
cat results/progan_independent/independent_s100.md
echo "$(date '+%F %T') s100 eval done"
