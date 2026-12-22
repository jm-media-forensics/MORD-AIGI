#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/reviewcode
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
LOG=/home/ubuntu/reviewcode/logs/r2_20261215
V1=/mnt/data/reviewcode_data/encctrl/v1
mkdir -p "$LOG"

for attempt in $(seq 1 2880); do
    if [ -f results/r2_20261215/factorial_summary.json ]; then break; fi
    if ! pgrep -f '[r]un_r2_followups_cloud3090.sh' >/dev/null; then
        echo "Factorial queue stopped before producing results; posthoc queue halted" >&2
        exit 1
    fi
    sleep 60
done
if [ ! -f results/r2_20261215/factorial_summary.json ]; then
    echo "Timed out waiting for factorial summary" >&2
    exit 1
fi

models=()
for seed in 1 2 3; do
    for branch in bcpr pid; do
        tag="r2_val_${branch}_s${seed}"
        models+=(--model "$branch:$tag:checkpoints/${branch}_encv1agg_s${seed}/model_last.pth")
    done
done
"$PY" dump_logits.py --test_root "$V1/val" --cap 800 --conditions clean \
    "${models[@]}" --out_dir logits/r2_v1_val_s123 \
    > "$LOG/eval_val_s123.log" 2>&1
"$PY" r2_20261215/posthoc_metrics.py \
    --out results/r2_20261215/posthoc_metrics \
    > "$LOG/posthoc_metrics.log" 2>&1
echo "Completed calibration, weighted fusion and low-FPR analysis at $(date -Is)"
