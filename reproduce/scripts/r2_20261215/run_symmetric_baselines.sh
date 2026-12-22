#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/reviewcode
exec 9>/tmp/reviewcode_symmetric_baselines.lock
flock -n 9 || exit 1
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/r2_sym256_qtable
LOG=logs/r2_20261215
OUT=logits/r2_symmetric_baselines
mkdir -p "$LOG" "$OUT" results/r2_20261215

# These processes are waiting for cloud results. Reserve this GPU for the
# baseline comparison, then let the earlier evaluation queues continue.
paused=()
release_gpu() {
    for process in "${paused[@]}"; do kill -CONT "$process" 2>/dev/null || true; done
}
trap release_gpu EXIT
for pattern in '[r]un_r2_followups_cloud3090.sh' '[r]un_posthoc_after_factorial.sh'; do
    while read -r process; do
        kill -STOP "$process"
        paused+=("$process")
    done < <(pgrep -f "$pattern" || true)
done

for seed in 1 2 3; do
    # FreqNet runs on the 3090 while this GPU trains NPR and UnivFD.
    for method in npr univfd; do
        name="r2_symtab_${method}_s${seed}"
        checkpoint="checkpoints/$name/model_epoch_last.pth"
        if [ "$method" = univfd ]; then checkpoint="checkpoints/$name/fc_best.pth"; fi
        if [ ! -f "checkpoints/$name/done.json" ]; then
            echo "$(date -Is) START $name"
            if [ "$method" = univfd ]; then
                "$PY" -u r2_20261215/train_symmetric_univfd.py \
                    --aug aggressive --seed "$seed" --data_root "$DATA" --test_split none \
                    --batch_size 64 --lr 0.001 --epochs 100 --patience 5 --num_workers 4 \
                    --output_dir "checkpoints/$name" >> "$LOG/train_${name}.log" 2>&1
                test -s "$checkpoint"
                printf '{"seed":%s,"method":"univfd"}\n' "$seed" > "checkpoints/$name/done.json"
            else
                "$PY" -u r2_20261215/train_symmetric_baseline.py \
                    --method "$method" --seed "$seed" --data "$DATA" --name "$name" \
                    >> "$LOG/train_${name}.log" 2>&1
            fi
            echo "$(date -Is) TRAIN_DONE $name"
        fi
        if [ ! -f "$OUT/$name.npz" ]; then
            "$PY" -u r2_20261215/eval_symmetric_baselines.py --test_root "$DATA/test" --cap 800 \
                --batch_size 16 --num_workers 4 --model "$method:$name:$checkpoint" \
                --out_dir "$OUT" > "$LOG/eval_${name}.log" 2>&1
        fi
        "$PY" method_family_table.py --dir "$OUT" --method "$method=$name" \
            > "results/r2_20261215/${name}.md"
        echo "$(date -Is) EVAL_DONE $name"
    done
done

KEY=<cloud-ssh-key>
HOST=<cloud-host>
for seed in 1 2 3; do
    name="r2_symtab_freqnet_s${seed}"
    echo "$(date -Is) WAIT_CLOUD $name"
    for attempt in $(seq 1 2880); do
        if ssh -i "$KEY" -p <port> -o BatchMode=yes -o ConnectTimeout=20 "$HOST" \
            test -f "/root/reviewcode/checkpoints/$name/done.json"; then break; fi
        sleep 60
    done
    ssh -i "$KEY" -p <port> -o BatchMode=yes "$HOST" \
        test -f "/root/reviewcode/checkpoints/$name/done.json"
    mkdir -p "checkpoints/$name"
    rsync -a --partial --exclude='*.tmp*' --exclude=done.json \
        -e "ssh -i $KEY -p <port> -o BatchMode=yes" \
        "$HOST:/root/reviewcode/checkpoints/$name/" "checkpoints/$name/"
    rsync -a -e "ssh -i $KEY -p <port> -o BatchMode=yes" \
        "$HOST:/root/reviewcode/checkpoints/$name/done.json" "checkpoints/$name/"

    # All five detectors see identical noise realizations in this paired pass.
    models=()
    for method in bcpr pid; do
        name="r2_symtab_${method}_s${seed}"
        models+=(--model "$method:$name:checkpoints/r2_symtab_aggr_${method}_s${seed}/model_last.pth")
    done
    for method in npr freqnet univfd; do
        name="r2_symtab_${method}_s${seed}"
        checkpoint="checkpoints/$name/model_epoch_last.pth"
        if [ "$method" = univfd ]; then checkpoint="checkpoints/$name/fc_best.pth"; fi
        models+=(--model "$method:$name:$checkpoint")
    done
    "$PY" -u r2_20261215/eval_symmetric_baselines.py --test_root "$DATA/test" --cap 800 \
        --batch_size 16 --num_workers 4 "${models[@]}" --out_dir "$OUT" \
        > "$LOG/eval_symtab_all_s${seed}.log" 2>&1
    methods=()
    for method in bcpr pid npr freqnet univfd; do
        specs=()
        for current in $(seq 1 "$seed"); do specs+=("r2_symtab_${method}_s${current}"); done
        joined=$(IFS=,; echo "${specs[*]}")
        methods+=(--method "$method=$joined")
    done
    specs=()
    for current in $(seq 1 "$seed"); do
        specs+=("r2_symtab_bcpr_s${current}+r2_symtab_pid_s${current}")
    done
    joined=$(IFS=,; echo "${specs[*]}")
    methods+=(--method "MORD=$joined")
    "$PY" method_family_table.py --dir "$OUT" "${methods[@]}" \
        > "results/r2_20261215/symmetric_baselines_s1_to_s${seed}.md"
    echo "$(date -Is) SUMMARY_DONE seeds_1_to_$seed"
done
date -Is > results/r2_20261215/symmetric_baselines_done.txt
