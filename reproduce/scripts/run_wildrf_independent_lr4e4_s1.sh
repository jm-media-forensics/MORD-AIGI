#!/usr/bin/env bash
# WildRF seed 1 with the original learning rate (4e-4): train BCPR and PiD,
# select the epoch on validation, test once. The 1e-4 run is kept unchanged.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results/wildrf_independent checkpoints

PY=${PY:-$HOME/anaconda3/envs/npr/bin/python}
DATA=${WILDRF_DATA:-$HOME/workspace/NPR-DeepfakeDetection-main2/datasets/WildRF}
CKPTS=${WILDRF_CKPTS:-$HOME/reviewcode/checkpoints}
OUT=results/wildrf_independent
TAG=lr4e4_s1

for branch in bcpr pid; do
  name="wildrf_${branch}_${TAG}"
  dir="$CKPTS/$name"
  if [ -s "$dir/done.json" ] && [ -s "$dir/model_epoch_99.pth" ]; then
    echo "$(date '+%F %T') skip complete $name"
    continue
  fi
  if [ -e "$dir" ]; then
    echo "Incomplete $name exists; inspect before resuming" >&2
    exit 1
  fi
  echo "$(date '+%F %T') training $name"
  "$PY" train_wildrf_branch.py --branch "$branch" --seed 1 \
    --name "$name" --dataroot "$DATA" --classes wild \
    --batch_size 64 --delr_freq 10 --lr 0.0004 --niter 100 \
    --cropSize 224 --checkpoints_dir "$CKPTS" \
    > "logs/$name.log" 2>&1
  test -s "$dir/done.json"
done

if [ ! -s "$OUT/selection_$TAG.json" ]; then
  echo "$(date '+%F %T') selecting epoch on validation"
  "$PY" select_wildrf_independent.py \
    --bcpr_dir "$CKPTS/wildrf_bcpr_$TAG" --pid_dir "$CKPTS/wildrf_pid_$TAG" \
    --val_dir "$DATA/val" --out "$OUT/selection_$TAG.json" \
    > "logs/wildrf_${TAG}_selection.log" 2>&1
fi
best=$("$PY" -c "import json; print(json.load(open('$OUT/selection_$TAG.json'))['selected_epoch'])")
echo "$(date '+%F %T') evaluating selected epoch $best"
"$PY" ufd_ci.py --ckpt "$CKPTS/wildrf_bcpr_$TAG/model_epoch_${best}.pth" \
  --pid_ckpt "$CKPTS/wildrf_pid_$TAG/model_epoch_${best}.pth" \
  --tag "independent_$TAG" --sets wildrf --bootstrap 500 \
  --out_dir "$OUT" > "logs/wildrf_${TAG}_eval.log" 2>&1
echo "$(date '+%F %T') WildRF $TAG complete"
