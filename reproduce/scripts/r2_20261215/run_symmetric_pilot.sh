#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/reviewcode
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/r2_sym256_q95
LOG=/home/ubuntu/reviewcode/logs/r2_20261215
mkdir -p "$LOG"

if [ ! -f "$DATA/manifest.json" ]; then
    "$PY" r2_20261215/make_symmetric.py --out "$DATA" --workers 8 > "$LOG/build.log" 2>&1
fi

for branch in bcpr pid; do
    name="r2_sym_aggr_${branch}_s1"
    if [ ! -f "checkpoints/$name/done.json" ]; then
        "$PY" train_branch.py --branch "$branch" --seed 1 --name "$name" \
            --dataroot "$DATA" --val_dir "$DATA/val/stable_diffusion_v_1_4" \
            --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 \
            --niter 50 --cropSize 224 --aug_preset aggressive --num_threads 8 \
            > "$LOG/train_${branch}_s1.log" 2>&1
    fi
done

"$PY" dump_logits.py --test_root "$DATA/test" --cap 800 \
    --model "bcpr:r2_sym_bcpr_s1:checkpoints/r2_sym_aggr_bcpr_s1/model_last.pth" \
    --model "pid:r2_sym_pid_s1:checkpoints/r2_sym_aggr_pid_s1/model_last.pth" \
    --out_dir logits/r2_sym_aggr_s1 > "$LOG/eval_s1.log" 2>&1
"$PY" fuse_pairs.py \
    --npz logits/r2_sym_aggr_s1/r2_sym_bcpr_s1.npz logits/r2_sym_aggr_s1/r2_sym_pid_s1.npz \
    --pair r2_sym_bcpr_s1+r2_sym_pid_s1 \
    --out results/r2_sym_aggr_s1 > "$LOG/summary_s1.log" 2>&1

echo "Completed symmetric pilot at $(date -Is)"
