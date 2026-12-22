#!/usr/bin/env bash
set -euo pipefail

cd /root/reviewcode
export MORD_REPO=/root/MORD-AIGI
PY=/root/miniconda3/bin/python
DATA=/root/autodl-tmp/r2_data
LOG=/root/reviewcode/logs/r2_20261215
mkdir -p "$LOG" /root/reviewcode/checkpoints

# The first raw/clean BCPR model was already running when seed priority changed.
# Its original parent shell is stopped so it cannot launch a second model.
for attempt in $(seq 1 480); do
    if [ -f checkpoints/r2_fact_raw_clean_bcpr_s1/done.json ]; then break; fi
    if ! kill -0 4876 2>/dev/null; then
        echo "First model stopped before its done marker" >&2
        exit 1
    fi
    sleep 30
done
test -f checkpoints/r2_fact_raw_clean_bcpr_s1/done.json
kill -KILL 4861 2>/dev/null || true

for arm in raw v1; do
    test -f "$DATA/$arm/TRANSFER_DONE"
    test "$(find "$DATA/$arm/train/stable_diffusion_v_1_4" -type f | wc -l)" -eq 10800
    test "$(find "$DATA/$arm/val/stable_diffusion_v_1_4" -type f | wc -l)" -eq 1200
done

# Complete all four factorial cells of seed 1 first. V1/aggressive already
# exists on the lab server, so the cloud needs only these three arms.
run_one() {
    local branch="$1" name="$2"
    "$PY" r2_20261215/cloud3090_train_entry.py \
        --branch "$branch" --seed "$seed" --name "$name" \
        --dataroot "$data" --val_dir "$data/val/stable_diffusion_v_1_4" \
        --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 \
        --niter 50 --cropSize 224 --aug_preset aggressive \
        --aug_weight "$weight" --num_threads 8 --save_every 0
}

for seed in 1 2 3; do
    for arm in raw_clean raw_aggr v1_clean; do
        case "$arm" in
            raw_clean) data="$DATA/raw"; weight=0 ;;
            raw_aggr) data="$DATA/raw"; weight=0.5 ;;
            v1_clean) data="$DATA/v1"; weight=0 ;;
        esac
        jobs=()
        for branch in bcpr pid; do
            name="r2_fact_${arm}_${branch}_s${seed}"
            if [ -f "checkpoints/$name/done.json" ]; then
                echo "Already complete: $name"
                continue
            fi
            if [ "$name" = "r2_fact_raw_clean_pid_s1" ] &&
               [ -f r2_20261215/cloud3090_parallel_pid_s1.pid ]; then
                parallel_pid=$(cat r2_20261215/cloud3090_parallel_pid_s1.pid)
                while [ ! -f "checkpoints/$name/done.json" ]; do
                    if ! kill -0 "$parallel_pid" 2>/dev/null; then
                        echo "Parallel PiD stopped; resuming from its latest saved epoch" >&2
                        run_one "$branch" "$name" > "$LOG/train_${name}_resume.log" 2>&1
                        break
                    fi
                    sleep 30
                done
                echo "Parallel run complete: $name"
                continue
            fi
            echo "$(date -Is) START $name"
            run_one "$branch" "$name" > "$LOG/train_${name}.log" 2>&1 &
            jobs+=("$!")
        done
        failed=0
        for job in "${jobs[@]}"; do
            if ! wait "$job"; then failed=1; fi
        done
        if [ "$failed" -ne 0 ]; then
            echo "Parallel run failed in ${arm}/seed${seed}; retrying unfinished branches sequentially" >&2
            for branch in bcpr pid; do
                name="r2_fact_${arm}_${branch}_s${seed}"
                if [ ! -f "checkpoints/$name/done.json" ]; then
                    run_one "$branch" "$name" > "$LOG/train_${name}_resume.log" 2>&1
                fi
            done
        fi
        for branch in bcpr pid; do
            name="r2_fact_${arm}_${branch}_s${seed}"
            test -f "checkpoints/$name/done.json"
            echo "$(date -Is) DONE $name"
        done
    done
    date -Is > "/root/reviewcode/r2_20261215/cloud3090_seed${seed}_done.txt"
    if [ "$seed" -eq 1 ]; then
        for attempt in $(seq 1 120); do
            if [ -f "$DATA/raw/TEST_TRANSFER_DONE" ] && [ -f "$DATA/v1/TEST_TRANSFER_DONE" ]; then
                break
            fi
            sleep 60
        done
        test -f "$DATA/raw/TEST_TRANSFER_DONE"
        test -f "$DATA/v1/TEST_TRANSFER_DONE"

        raw_models=()
        for arm in raw_clean raw_aggr; do
            for branch in bcpr pid; do
                name="r2_fact_${arm}_${branch}_s1"
                raw_models+=(--model "$branch:$name:checkpoints/$name/model_last.pth")
            done
        done
        "$PY" r2_20261215/cloud3090_eval_entry.py \
            --test_root "$DATA/raw/test" --cap 800 --conditions clean \
            "${raw_models[@]}" --out_dir logits/r2_factor_raw \
            > "$LOG/eval_factor_raw_seed1_cloud.log" 2>&1

        v1_models=()
        for branch in bcpr pid; do
            name="r2_fact_v1_clean_${branch}_s1"
            v1_models+=(--model "$branch:$name:checkpoints/$name/model_last.pth")
            v1_models+=(--model "$branch:${branch}_encv1agg:checkpoints/${branch}_encv1agg_s1/model_last.pth")
        done
        "$PY" r2_20261215/cloud3090_eval_entry.py \
            --test_root "$DATA/v1/test" --cap 800 --conditions clean \
            "${v1_models[@]}" --out_dir logits/r2_factor_v1_clean \
            > "$LOG/eval_factor_v1_clean_seed1_cloud.log" 2>&1
        mkdir -p logits/r2_factor_v1aggr_cloud_seed1
        cp logits/r2_factor_v1_clean/bcpr_encv1agg.npz \
            logits/r2_factor_v1_clean/pid_encv1agg.npz \
            logits/r2_factor_v1aggr_cloud_seed1/
        date -Is > /root/reviewcode/r2_20261215/cloud3090_seed1_eval_done.txt
    fi
done

date -Is > /root/reviewcode/r2_20261215/cloud3090_factorial_done.txt
