#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/reviewcode
exec 10>/tmp/reviewcode_order_control_split.lock
flock -n 10 || exit 1
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/r2_order_roi512
LOG=logs/r2_20261215
mkdir -p "$LOG"

# The baseline queue was retired after verifying FreqNet's full resume state.
# Return to that queue after this priority experiment, including on an error.
continue_baselines() {
    nohup bash r2_20261215/run_symmetric_baselines.sh \
        >> "$LOG/run_symmetric_baselines.log" 2>&1 < /dev/null &
}
trap continue_baselines EXIT
while pgrep -f '[t]rain_symmetric_baseline.py.*--name r2_symtab_freqnet_s1' >/dev/null; do sleep 2; done
for attempt in $(seq 1 1440); do
    if [ -f "$DATA/manifest.json" ]; then break; fi
    if ! pgrep -f '[m]ake_order_control.py' >/dev/null; then
        echo 'Order-control dataset builder ended without completion' >&2
        exit 1
    fi
    sleep 30
done
test -f "$DATA/manifest.json"

for order in jpeg_then_resize resize_then_jpeg; do
    if [ "$order" = resize_then_jpeg ]; then
        echo "$(date -Is) waiting for the cloud order arm"
        KEY=<cloud-ssh-key>
        CLOUD=(ssh -i "$KEY" -p <port> -o BatchMode=yes -o ConnectTimeout=20 <cloud-host>)
        for attempt in $(seq 1 1440); do
            if "${CLOUD[@]}" test -f /root/reviewcode/r2_20261215/cloud_order_post_done.txt; then break; fi
            sleep 30
        done
        "${CLOUD[@]}" test -f /root/reviewcode/r2_20261215/cloud_order_post_done.txt
        "${CLOUD[@]}" 'cd /root/reviewcode; tar -cf - checkpoints/r2_order_resize_then_jpeg_*_s1' | tar -xf -
        scp -i "$KEY" -P <port> -o BatchMode=yes \
            <cloud-host>:/root/autodl-tmp/order_env/READY.json \
            results/r2_20261215/order_runtime_cloud.json
        for branch in bcpr pid npr; do
            name="r2_order_${order}_${branch}_s1"
            test -f "checkpoints/$name/done.json"
        done
    fi
    for branch in bcpr pid npr; do
        name="r2_order_${order}_${branch}_s1"
        if [ -f "checkpoints/$name/done.json" ]; then continue; fi
        # Adopt the already-running first-arm subprocess without interrupting it.
        if pgrep -f "[t]rain_branch_resumable.py.*--name $name|[t]rain_symmetric_baseline.py.*--name $name" >/dev/null; then
            echo "$(date -Is) adopting existing $name"
            while pgrep -f "[t]rain_branch_resumable.py.*--name $name|[t]rain_symmetric_baseline.py.*--name $name" >/dev/null; do sleep 5; done
            if [ -f "checkpoints/$name/done.json" ]; then continue; fi
        fi
        echo "$(date -Is) START $name"
        if [ "$branch" = npr ]; then
            "$PY" -u r2_20261215/train_symmetric_baseline.py --method npr --seed 1 \
                --data "$DATA/$order" --name "$name" > "$LOG/train_${name}.log" 2>&1
        else
            "$PY" -u r2_20261215/train_branch_resumable.py \
                --branch "$branch" --seed 1 --name "$name" --dataroot "$DATA/$order" \
                --val_dir "$DATA/$order/val/stable_diffusion_v_1_4" \
                --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 \
                --cropSize 224 --aug_preset aggressive --num_threads 8 --save_every 0 \
                > "$LOG/train_${name}.log" 2>&1
        fi
        echo "$(date -Is) TRAIN_DONE $name"
    done
    # Evaluate this training arm on its matched test order immediately.
    models=()
    for branch in bcpr pid npr; do
        name="r2_order_${order}_${branch}_s1"
        checkpoint="checkpoints/$name/model_last.pth"
        if [ "$branch" = npr ]; then checkpoint="checkpoints/$name/model_epoch_last.pth"; fi
        models+=(--model "$branch:$name:$checkpoint")
    done
    "$PY" -u r2_20261215/eval_symmetric_baselines.py --test_root "$DATA/$order/test" --cap 800 \
        --batch_size 32 --num_workers 4 "${models[@]}" --out_dir "logits/r2_order_matched_seed1/$order" \
        > "$LOG/eval_order_matched_${order}.log" 2>&1
    "$PY" method_family_table.py --dir "logits/r2_order_matched_seed1/$order" \
        --method "BCPR=r2_order_${order}_bcpr_s1" --method "PiD=r2_order_${order}_pid_s1" \
        --method "MORD=r2_order_${order}_bcpr_s1+r2_order_${order}_pid_s1" \
        --method "NPR=r2_order_${order}_npr_s1" \
        > "results/r2_20261215/order_${order}_seed1.md"
done

models=()
for train in jpeg_then_resize resize_then_jpeg; do
    for branch in bcpr pid npr; do
        name="r2_order_${train}_${branch}_s1"
        checkpoint="checkpoints/$name/model_last.pth"
        if [ "$branch" = npr ]; then checkpoint="checkpoints/$name/model_epoch_last.pth"; fi
        models+=(--model "$branch:$name:$checkpoint")
    done
done
for test in jpeg_then_resize resize_then_jpeg; do
    # All six models see identical perturbed inputs. Resetting the RNG with the
    # same model-spec order also pairs the noise realization across test arms.
    "$PY" -u r2_20261215/eval_symmetric_baselines.py --test_root "$DATA/$test/test" --cap 800 \
        --batch_size 32 --num_workers 4 "${models[@]}" --out_dir "logits/r2_order_seed1/$test" \
        > "$LOG/eval_order_cross_${test}.log" 2>&1
done
"$PY" r2_20261215/order_control_summary.py > "$LOG/order_control_seed1_summary.log" 2>&1
date -Is > results/r2_20261215/order_control_seed1_done.txt
