#!/usr/bin/env bash
# UFD and Self-Synthesis share one ProGAN training recipe. Run one branch at a
# time: a BCPR run alone approaches the memory limit of the 12 GB lab GPU.
# Usage: cd ~/reviewcode && SEEDS='1 2 3' bash run_progan_independent.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results/progan_independent

PY=${PY:-$HOME/anaconda3/envs/npr/bin/python}
DATA=${PROGAN_DATA:-$HOME/workspace/NPR-DeepfakeDetection-main2/datasets/ForenSynths_train_val}
CKPTS=${PROGAN_CKPTS:-$HOME/reviewcode/checkpoints}
SEEDS=${SEEDS:-1 2 3}

for seed in $SEEDS; do
  for branch in bcpr pid; do
    name="progan_${branch}_s${seed}"
    checkpoint="$CKPTS/$name/model_last.pth"
    if [ -s "$checkpoint" ] && [ -f "$CKPTS/$name/done.json" ]; then
      echo "skip completed $name"
      continue
    fi
    echo "$(date '+%F %T') train $name"
    "$PY" train_progan_branch.py --branch "$branch" --seed "$seed" \
      --name "$name" --dataroot "$DATA" --classes car,cat,chair,horse \
      --batch_size 64 --delr_freq 10 --lr 0.0004 --niter 50 \
      --cropSize 224 --checkpoints_dir "$CKPTS" > "logs/$name.log" 2>&1
    test -s "$checkpoint"
    test -f "$CKPTS/$name/done.json"
  done

  echo "$(date '+%F %T') evaluate seed $seed on UFD and Self-Synthesis"
  "$PY" ufd_ci.py --ckpt "$CKPTS/progan_bcpr_s${seed}/model_last.pth" \
    --pid_ckpt "$CKPTS/progan_pid_s${seed}/model_last.pth" \
    --tag "independent_s${seed}" --sets ufd,selfsyn --bootstrap 500 \
    --out_dir results/progan_independent > "logs/progan_independent_s${seed}_eval.log" 2>&1
done

completed=()
for seed in 1 2 3; do
  if [ -s "results/progan_independent/independent_s${seed}.json" ]; then
    completed+=("$seed")
  fi
done
if [ "${#completed[@]}" -ge 2 ]; then
  "$PY" summarize_progan_seeds.py --dir results/progan_independent \
    --seeds "${completed[@]}" --out results/progan_independent/seed_summary.md
else
  echo "summary pending: fewer than two completed seeds"
fi
echo "$(date '+%F %T') complete"
