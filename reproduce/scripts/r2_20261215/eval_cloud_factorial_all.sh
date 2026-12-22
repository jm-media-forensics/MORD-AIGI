#!/usr/bin/env bash
set -euo pipefail
cd /root/reviewcode
exec 9>/tmp/reviewcode_cloud_factorial_eval.lock
flock -n 9 || exit 1
test -f r2_20261215/cloud3090_factorial_done.txt
PY=/root/miniconda3/bin/python
export MORD_REPO=/root/MORD-AIGI
LOG=logs/r2_20261215
models=()
for arm in raw_clean raw_aggr; do
    for seed in 1 2 3; do
        for branch in bcpr pid; do
            name="r2_fact_${arm}_${branch}_s${seed}"
            models+=(--model "$branch:$name:checkpoints/$name/model_last.pth")
        done
    done
done
"$PY" -u r2_20261215/cloud3090_eval_entry.py \
    --test_root /root/autodl-tmp/r2_data/raw/test --cap 800 --conditions clean \
    --batch_size 64 --num_workers 8 "${models[@]}" --out_dir logits/r2_factor_raw \
    > "$LOG/eval_factor_all_raw_cloud.log" 2>&1

models=()
for seed in 1 2 3; do
    for branch in bcpr pid; do
        name="r2_fact_v1_clean_${branch}_s${seed}"
        models+=(--model "$branch:$name:checkpoints/$name/model_last.pth")
        tag="${branch}_encv1agg"
        if [ "$seed" -ne 1 ]; then tag="${tag}_s${seed}"; fi
        models+=(--model "$branch:$tag:checkpoints/${branch}_encv1agg_s${seed}/model_last.pth")
    done
done
"$PY" -u r2_20261215/cloud3090_eval_entry.py \
    --test_root /root/autodl-tmp/r2_data/v1/test --cap 800 --conditions clean \
    --batch_size 64 --num_workers 8 "${models[@]}" --out_dir logits/r2_factor_v1_clean \
    > "$LOG/eval_factor_all_v1_cloud.log" 2>&1
mkdir -p logits/encctrl_v1_aggr
for seed in 1 2 3; do
    for branch in bcpr pid; do
        tag="${branch}_encv1agg"
        if [ "$seed" -ne 1 ]; then tag="${tag}_s${seed}"; fi
        cp "logits/r2_factor_v1_clean/$tag.npz" logits/encctrl_v1_aggr/
    done
done
"$PY" r2_20261215/factorial_summary.py --out results/r2_20261215/factorial_summary_cloud \
    > "$LOG/factorial_summary_cloud.log" 2>&1
date -Is > r2_20261215/cloud3090_factorial_eval_done.txt
