#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/reviewcode
exec 9>/tmp/reviewcode_order_early_clean.lock
flock -n 9 || exit 1
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/r2_order_roi512
for attempt in $(seq 1 1440); do
    ready=1
    for branch in bcpr pid; do
        name="r2_order_resize_then_jpeg_${branch}_s1"
        test -f "checkpoints/$name/done.json" || ready=0
        test -s "checkpoints/$name/model_last.pth" || ready=0
    done
    if [ "$ready" -eq 1 ]; then break; fi
    sleep 30
done
test "$ready" -eq 1
models=()
for train in jpeg_then_resize resize_then_jpeg; do
    for branch in bcpr pid; do
        name="r2_order_${train}_${branch}_s1"
        models+=(--model "$branch:$name:checkpoints/$name/model_last.pth")
    done
done
for test in jpeg_then_resize resize_then_jpeg; do
    "$PY" -u r2_20261215/eval_symmetric_baselines.py --test_root "$DATA/$test/test" --cap 800 \
        --conditions clean --batch_size 16 --num_workers 4 "${models[@]}" \
        --out_dir "logits/r2_order_early_clean_seed1/$test" \
        > "logs/r2_20261215/eval_order_early_clean_${test}.log" 2>&1
done
"$PY" r2_20261215/order_early_clean_summary.py \
    > logs/r2_20261215/order_early_clean_summary.log 2>&1
date -Is > results/r2_20261215/order_early_clean_seed1_done.txt
