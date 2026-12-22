#!/usr/bin/env bash
# The original clean GenImage runner is paused after starting seed-2 PiD.
# Finish seed-2 evaluation here, then wait for seed-3 checkpoints trained on
# the second server and evaluate them on the original server's test data.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results/genimage_clean_independent
PY=${PY:-$HOME/anaconda3/envs/npr/bin/python}
CKPTS=${GENIMAGE_CKPTS:-$HOME/reviewcode/checkpoints}
TRAIN_PID=${TRAIN_PID:-3933638}

echo "$(date '+%F %T') waiting for seed-2 PiD training"
while [ ! -s "$CKPTS/genimage_clean_pid_s2/done.json" ] ||
      [ ! -s "$CKPTS/genimage_clean_pid_s2/model_last.pth" ]; do
  state=$(ps -p "$TRAIN_PID" -o stat= 2>/dev/null || true)
  if [ -z "$state" ] || [[ "$state" == Z* ]]; then
    echo "Seed-2 PiD process ended without a complete checkpoint" >&2
    exit 1
  fi
  sleep 30
done
sleep 15
if [ ! -s results/genimage_clean_independent/independent_s2.json ]; then
  echo "$(date '+%F %T') evaluating GenImage seed 2"
  "$PY" ufd_ci.py --ckpt "$CKPTS/genimage_clean_bcpr_s2/model_last.pth" \
    --pid_ckpt "$CKPTS/genimage_clean_pid_s2/model_last.pth" \
    --tag independent_s2 --sets genimage --bootstrap 500 \
    --out_dir results/genimage_clean_independent \
    > logs/genimage_clean_s2_eval.log 2>&1
fi
test -s results/genimage_clean_independent/independent_s2.json
echo "$(date '+%F %T') seed 2 evaluated; waiting for imported seed-3 checkpoints"
while [ ! -s results/genimage_clean_independent/seed3_transfer_complete ] ||
      [ ! -s "$CKPTS/genimage_clean_bcpr_s3/done.json" ] ||
      [ ! -s "$CKPTS/genimage_clean_bcpr_s3/model_last.pth" ] ||
      [ ! -s "$CKPTS/genimage_clean_pid_s3/done.json" ] ||
      [ ! -s "$CKPTS/genimage_clean_pid_s3/model_last.pth" ]; do
  sleep 60
done
if [ ! -s results/genimage_clean_independent/independent_s3.json ]; then
  echo "$(date '+%F %T') evaluating imported GenImage seed 3"
  "$PY" ufd_ci.py --ckpt "$CKPTS/genimage_clean_bcpr_s3/model_last.pth" \
    --pid_ckpt "$CKPTS/genimage_clean_pid_s3/model_last.pth" \
    --tag independent_s3 --sets genimage --bootstrap 500 \
    --out_dir results/genimage_clean_independent \
    > logs/genimage_clean_s3_eval.log 2>&1
fi
"$PY" summarize_genimage_seeds.py --dir results/genimage_clean_independent \
  --out results/genimage_clean_independent/seed_summary.md
echo "$(date '+%F %T') GenImage clean seeds 1-3 complete"
