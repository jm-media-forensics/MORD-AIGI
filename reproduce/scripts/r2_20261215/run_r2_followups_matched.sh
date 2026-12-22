#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/reviewcode
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
LOG=/home/ubuntu/reviewcode/logs/r2_20261215
SYM=/mnt/data/reviewcode_data/r2_sym256_qtable
V1=/mnt/data/reviewcode_data/encctrl/v1
RAW=/home/ubuntu/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out
RAWVAL=/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/val/stable_diffusion_v_1_4
RAWTEST=/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test
mkdir -p "$LOG"

# Respect the existing sensitivity queue and never run two GPU jobs together.
for attempt in $(seq 1 1440); do
    if [ -f results/r2_20261215/variant_sensitivity.json ]; then break; fi
    if ! pgrep -f '[r]un_sensitivity_after_pilot.sh' >/dev/null; then
        echo "Sensitivity queue stopped before producing results; follow-ups halted" >&2
        exit 1
    fi
    sleep 60
done
if [ ! -f results/r2_20261215/variant_sensitivity.json ]; then
    echo "Timed out waiting for sensitivity summary" >&2
    exit 1
fi

# Use the tighter symmetric control as the three-seed primary comparison.
# It retains the V1 quantization tables, chroma subsampling, and generated-real
# pairing, changing only the common final decode/resize/re-encode sequence.
for attempt in $(seq 1 720); do
    if [ -f "$SYM/manifest.json" ]; then break; fi
    if ! pgrep -f '[m]ake_symmetric_matched.py' >/dev/null; then
        echo "Matched-table data builder stopped before manifest; queue halted" >&2
        exit 1
    fi
    sleep 60
done
if [ ! -f "$SYM/manifest.json" ]; then
    echo "Timed out waiting for matched-table dataset" >&2
    exit 1
fi
for seed in 1 2 3; do
    for branch in bcpr pid; do
        name="r2_symtab_aggr_${branch}_s${seed}"
        if [ ! -f "checkpoints/$name/done.json" ]; then
            "$PY" train_branch.py --branch "$branch" --seed "$seed" --name "$name" \
                --dataroot "$SYM" --val_dir "$SYM/val/stable_diffusion_v_1_4" \
                --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 \
                --niter 50 --cropSize 224 --aug_preset aggressive --num_threads 8 \
                > "$LOG/train_symtab_${branch}_s${seed}.log" 2>&1
        fi
    done
done

"$PY" dump_logits.py --test_root "$SYM/test" --cap 800 \
    --model bcpr:r2_symtab_bcpr_s1:checkpoints/r2_symtab_aggr_bcpr_s1/model_last.pth \
    --model pid:r2_symtab_pid_s1:checkpoints/r2_symtab_aggr_pid_s1/model_last.pth \
    --model bcpr:r2_symtab_bcpr_s2:checkpoints/r2_symtab_aggr_bcpr_s2/model_last.pth \
    --model pid:r2_symtab_pid_s2:checkpoints/r2_symtab_aggr_pid_s2/model_last.pth \
    --model bcpr:r2_symtab_bcpr_s3:checkpoints/r2_symtab_aggr_bcpr_s3/model_last.pth \
    --model pid:r2_symtab_pid_s3:checkpoints/r2_symtab_aggr_pid_s3/model_last.pth \
    --out_dir logits/r2_symtab_aggr_s123 > "$LOG/eval_symtab_s123.log" 2>&1
"$PY" r2_20261215/symmetric_summary.py \
    --logits-folder logits/r2_symtab_aggr_s123 --prefix r2_symtab \
    --out results/r2_20261215/symmetric_matched_summary \
    > "$LOG/symmetric_matched_summary.log" 2>&1

# Matched 2x2 clean-accuracy factorial: format (raw/V1) x augmentation
# (clean-only/aggressive), with 50 epochs and three independent seed pairs.
# The V1/aggressive arm already exists and is reused unchanged.
for arm in raw_clean raw_aggr v1_clean; do
    case "$arm" in
        raw_clean) data="$RAW"; val="$RAWVAL"; weight=0 ;;
        raw_aggr) data="$RAW"; val="$RAWVAL"; weight=0.5 ;;
        v1_clean) data="$V1"; val="$V1/val/stable_diffusion_v_1_4"; weight=0 ;;
    esac
    for seed in 1 2 3; do
        for branch in bcpr pid; do
            name="r2_fact_${arm}_${branch}_s${seed}"
            if [ ! -f "checkpoints/$name/done.json" ]; then
                "$PY" r2_20261215/train_branch_clean.py \
                    --branch "$branch" --seed "$seed" --name "$name" \
                    --dataroot "$data" --val_dir "$val" \
                    --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 \
                    --niter 50 --cropSize 224 --aug_preset aggressive \
                    --aug_weight "$weight" --num_threads 8 \
                    > "$LOG/train_${name}.log" 2>&1
            fi
        done
    done
done

raw_models=()
for arm in raw_clean raw_aggr; do
    for seed in 1 2 3; do
        for branch in bcpr pid; do
            name="r2_fact_${arm}_${branch}_s${seed}"
            raw_models+=(--model "$branch:$name:checkpoints/$name/model_last.pth")
        done
    done
done
"$PY" dump_logits.py --test_root "$RAWTEST" --cap 800 --conditions clean \
    "${raw_models[@]}" --out_dir logits/r2_factor_raw \
    > "$LOG/eval_factor_raw.log" 2>&1

v1_models=()
for seed in 1 2 3; do
    for branch in bcpr pid; do
        name="r2_fact_v1_clean_${branch}_s${seed}"
        v1_models+=(--model "$branch:$name:checkpoints/$name/model_last.pth")
    done
done
"$PY" dump_logits.py --test_root "$V1/test" --cap 800 --conditions clean \
    "${v1_models[@]}" --out_dir logits/r2_factor_v1_clean \
    > "$LOG/eval_factor_v1_clean.log" 2>&1

"$PY" r2_20261215/factorial_summary.py \
    --out results/r2_20261215/factorial_summary \
    > "$LOG/factorial_summary.log" 2>&1
echo "Completed symmetric three-seed and clean factorial at $(date -Is)"
