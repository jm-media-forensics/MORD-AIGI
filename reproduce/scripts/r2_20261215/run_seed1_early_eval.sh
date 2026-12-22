#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/reviewcode
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
LOG=/home/ubuntu/reviewcode/logs/r2_20261215
KEY=<cloud-ssh-key>
HOST=<cloud-host>
SSH=(ssh -i "$KEY" -p <port> -o BatchMode=yes "$HOST")
mkdir -p "$LOG"

# Seed 1 is evaluated on the cloud's same clean test pool for all four arms.
# Bring back only logits; this analysis uses no lab GPU time.
for attempt in $(seq 1 2880); do
    if "${SSH[@]}" test -f /root/reviewcode/r2_20261215/cloud3090_seed1_eval_done.txt; then
        break
    fi
    if ! "${SSH[@]}" "pgrep -f '[r]un_cloud3090_seedfirst.sh' >/dev/null"; then
        echo "Cloud seed-first runner stopped before seed-1 evaluation" >&2
        exit 1
    fi
    sleep 60
done
"${SSH[@]}" test -f /root/reviewcode/r2_20261215/cloud3090_seed1_eval_done.txt

for arm in raw_clean raw_aggr v1_clean; do
    for branch in bcpr pid; do
        name="r2_fact_${arm}_${branch}_s1"
        case "$arm" in
            raw_*) folder=logits/r2_factor_raw ;;
            v1_*) folder=logits/r2_factor_v1_clean ;;
        esac
        mkdir -p "$folder"
        rsync -a -e "ssh -i $KEY -p <port> -o BatchMode=yes" \
            "$HOST:/root/reviewcode/$folder/$name.npz" "$folder/$name.npz"
    done
done
folder=logits/r2_factor_v1aggr_cloud_seed1
mkdir -p "$folder"
for branch in bcpr pid; do
    name="${branch}_encv1agg"
    rsync -a -e "ssh -i $KEY -p <port> -o BatchMode=yes" \
        "$HOST:/root/reviewcode/$folder/$name.npz" "$folder/$name.npz"
done

"$PY" r2_20261215/factorial_seed1_summary.py \
    --out results/r2_20261215/factorial_seed1 \
    > "$LOG/factorial_seed1_summary.log" 2>&1
echo "Completed preliminary seed-1 factorial at $(date -Is)"
