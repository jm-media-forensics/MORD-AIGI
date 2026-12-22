#!/usr/bin/env bash
set -euo pipefail
cd /root/reviewcode
exec 9>/tmp/reviewcode_cloud_order_post.lock
flock -n 9 || exit 1
DATA=/root/autodl-tmp/order_data/resize_then_jpeg
ORDER_ENV=/root/autodl-tmp/order_env
LOG=logs/r2_20261215
mkdir -p "$LOG"
for attempt in $(seq 1 1440); do
    if [ -f /root/autodl-tmp/ORDER_ENV_TRANSFER_DONE ] && [ -f "$DATA/TRANSFER_DONE" ]; then break; fi
    sleep 30
done
test -f /root/autodl-tmp/ORDER_ENV_TRANSFER_DONE
test -f "$DATA/TRANSFER_DONE"
if [ ! -f "$ORDER_ENV/READY.json" ]; then
    tar -xzf /root/autodl-tmp/order_npr_runtime.tar.gz -C "$ORDER_ENV"
    "$ORDER_ENV/bin/python" "$ORDER_ENV/bin/conda-unpack"
    "$ORDER_ENV/bin/python" r2_20261215/order_runtime_info.py --out "$ORDER_ENV/READY.json" \
        --compare r2_20261215/order_runtime_lab.json > "$LOG/order_runtime_cloud.log" 2>&1
fi
PY="$ORDER_ENV/bin/python"
export MORD_REPO=/root/MORD-AIGI
for split in train val; do
    expected=10800
    if [ "$split" = val ]; then expected=1200; fi
    test "$(find "$DATA/$split" -type f -name '*.png' | wc -l)" -eq "$expected"
done

run_branch() {
    local branch="$1" name="r2_order_resize_then_jpeg_${1}_s1"
    "$PY" -u r2_20261215/train_branch_resumable.py \
        --branch "$branch" --seed 1 --name "$name" --dataroot "$DATA" \
        --val_dir "$DATA/val/stable_diffusion_v_1_4" --classes stable_diffusion_v_1_4 \
        --batch_size 64 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset aggressive \
        --num_threads 8 --save_every 0
}
jobs=()
for branch in bcpr pid; do
    name="r2_order_resize_then_jpeg_${branch}_s1"
    if [ ! -f "checkpoints/$name/done.json" ]; then
        echo "$(date -Is) START $name"
        run_branch "$branch" > "$LOG/train_${name}.log" 2>&1 &
        jobs+=("$!")
    fi
done
failed=0
for job in "${jobs[@]}"; do if ! wait "$job"; then failed=1; fi; done
if [ "$failed" -ne 0 ]; then
    for branch in bcpr pid; do
        name="r2_order_resize_then_jpeg_${branch}_s1"
        if [ ! -f "checkpoints/$name/done.json" ]; then
            run_branch "$branch" > "$LOG/train_${name}_resume.log" 2>&1
        fi
    done
fi
name=r2_order_resize_then_jpeg_npr_s1
if [ ! -f "checkpoints/$name/done.json" ]; then
    echo "$(date -Is) START $name"
    "$PY" -u r2_20261215/train_symmetric_baseline.py --method npr --seed 1 \
        --data "$DATA" --name "$name" > "$LOG/train_${name}.log" 2>&1
fi
for branch in bcpr pid npr; do
    test -f "checkpoints/r2_order_resize_then_jpeg_${branch}_s1/done.json"
done
date -Is > r2_20261215/cloud_order_post_done.txt
