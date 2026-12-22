#!/usr/bin/env bash
# WildRF seed 1: train BCPR and PiD sequentially, select on validation, test once.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results/wildrf_independent checkpoints

PY=${PY:-$HOME/anaconda3/envs/npr/bin/python}
DATA=${WILDRF_DATA:-$HOME/workspace/NPR-DeepfakeDetection-main2/datasets/WildRF}
CKPTS=${WILDRF_CKPTS:-$HOME/reviewcode/checkpoints}
OUT=results/wildrf_independent

for class in 0_real 1_fake; do
  test -d "$DATA/train/wild/$class"
  test -d "$DATA/val/$class"
done
for platform in facebook reddit twitter; do
  test -d "$DATA/test/$platform"
done
real_count=$(find "$DATA/train/wild/0_real" -maxdepth 1 -type f | wc -l)
fake_count=$(find "$DATA/train/wild/1_fake" -maxdepth 1 -type f | wc -l)
test "$real_count" -eq 1356 && test "$fake_count" -eq 1356

for branch in bcpr pid; do
  name="wildrf_${branch}_s1"
  dir="$CKPTS/$name"
  if [ -s "$dir/done.json" ] && [ -s "$dir/model_epoch_99.pth" ]; then
    echo "$(date '+%F %T') skip complete $name"
    continue
  fi
  if [ -e "$dir/done.json" ] || [ -e "$dir/model_epoch_-1.pth" ]; then
    echo "Incomplete $name exists; inspect before resuming" >&2
    exit 1
  fi
  echo "$(date '+%F %T') training $name"
  "$PY" train_wildrf_branch.py --branch "$branch" --seed 1 \
    --name "$name" --dataroot "$DATA" --classes wild \
    --batch_size 64 --delr_freq 10 --lr 0.0001 --niter 100 \
    --cropSize 224 --checkpoints_dir "$CKPTS" \
    > "logs/$name.log" 2>&1
  test -s "$dir/done.json"
  test -s "$dir/model_epoch_99.pth"
done

if [ ! -s "$OUT/selection_s1.json" ]; then
  echo "$(date '+%F %T') selecting WildRF seed 1 epoch on validation"
  "$PY" select_wildrf_independent.py \
    --bcpr_dir "$CKPTS/wildrf_bcpr_s1" --pid_dir "$CKPTS/wildrf_pid_s1" \
    --val_dir "$DATA/val" --out "$OUT/selection_s1.json" \
    > logs/wildrf_s1_selection.log 2>&1
fi
best=$("$PY" -c 'import json; print(json.load(open("results/wildrf_independent/selection_s1.json"))["selected_epoch"])')
echo "$(date '+%F %T') evaluating WildRF seed 1 selected epoch $best"
"$PY" ufd_ci.py --ckpt "$CKPTS/wildrf_bcpr_s1/model_epoch_${best}.pth" \
  --pid_ckpt "$CKPTS/wildrf_pid_s1/model_epoch_${best}.pth" \
  --tag independent_s1 --sets wildrf --bootstrap 500 \
  --out_dir "$OUT" > logs/wildrf_s1_eval.log 2>&1
test -s "$OUT/independent_s1.json"
echo "$(date '+%F %T') WildRF seed 1 complete"
