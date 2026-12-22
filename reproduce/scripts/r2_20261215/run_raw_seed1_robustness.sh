#!/usr/bin/env bash
set -euo pipefail
cd /root/reviewcode
export MORD_REPO=/root/MORD-AIGI
PY=/root/miniconda3/bin/python
LOG=logs/r2_20261215
OUT=logits/r2_raw_seed1_robustness
mkdir -p "$LOG"
models=()
for arm in raw_clean raw_aggr; do
    for branch in bcpr pid; do
        name="r2_fact_${arm}_${branch}_s1"
        test -f "checkpoints/$name/done.json"
        models+=(--model "$branch:$name:checkpoints/$name/model_last.pth")
    done
done
# All four models receive the same decoded and perturbed image in one pass.
# A fixed RNG seed also permits repeating this noise realization later.
"$PY" r2_20261215/cloud3090_robust_eval_entry.py \
    --test_root /root/autodl-tmp/r2_data/raw/test --cap 800 \
    --batch_size 32 --num_workers 4 "${models[@]}" --out_dir "$OUT" \
    > "$LOG/eval_raw_seed1_robustness.log" 2>&1
"$PY" r2_20261215/raw_seed1_robustness_summary.py \
    > "$LOG/raw_seed1_robustness_summary.log" 2>&1
date -Is > r2_20261215/raw_seed1_robustness_done.txt
