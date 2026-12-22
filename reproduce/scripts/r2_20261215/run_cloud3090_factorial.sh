#!/usr/bin/env bash
set -euo pipefail

cd /root/reviewcode
export MORD_REPO=/root/MORD-AIGI
PY=/root/miniconda3/bin/python
DATA=/root/autodl-tmp/r2_data
LOG=/root/reviewcode/logs/r2_20261215
mkdir -p "$LOG" /root/reviewcode/checkpoints

# The two training roots each contain the same 10,800 source identities.
# V1 is copied with its real-image symlinks dereferenced before this starts.
for arm in raw v1; do
    root="$DATA/$arm/train/stable_diffusion_v_1_4"
    if [ ! -f "$DATA/$arm/TRANSFER_DONE" ]; then
        echo "Missing verified transfer marker for $arm" >&2
        exit 1
    fi
    n=$(find "$root" -type f | wc -l)
    if [ "$n" -ne 10800 ]; then
        echo "Expected 10800 files in $root, found $n" >&2
        exit 1
    fi
    v="$DATA/$arm/val/stable_diffusion_v_1_4"
    n_val=$(find "$v" -type f | wc -l)
    if [ "$n_val" -ne 1200 ]; then
        echo "Expected 1200 validation files in $v, found $n_val" >&2
        exit 1
    fi
done

for arm in raw_clean raw_aggr v1_clean; do
    case "$arm" in
        raw_clean) data="$DATA/raw"; weight=0 ;;
        raw_aggr) data="$DATA/raw"; weight=0.5 ;;
        v1_clean) data="$DATA/v1"; weight=0 ;;
    esac
    for seed in 1 2 3; do
        for branch in bcpr pid; do
            name="r2_fact_${arm}_${branch}_s${seed}"
            if [ -f "checkpoints/$name/done.json" ]; then
                echo "Already complete: $name"
                continue
            fi
            echo "$(date -Is) START $name"
            "$PY" r2_20261215/cloud3090_train_entry.py \
                --branch "$branch" --seed "$seed" --name "$name" \
                --dataroot "$data" --val_dir "$data/val/stable_diffusion_v_1_4" \
                --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 \
                --niter 50 --cropSize 224 --aug_preset aggressive \
                --aug_weight "$weight" --num_threads 8 --save_every 0 \
                > "$LOG/train_${name}.log" 2>&1
            echo "$(date -Is) DONE $name"
        done
    done
done

date -Is > /root/reviewcode/r2_20261215/cloud3090_factorial_done.txt
