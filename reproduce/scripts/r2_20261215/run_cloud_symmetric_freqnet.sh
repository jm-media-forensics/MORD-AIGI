#!/usr/bin/env bash
set -euo pipefail
cd /root/reviewcode
exec 9>/tmp/reviewcode_cloud_symmetric_freqnet.lock
flock -n 9 || exit 1
DATA=/mnt/data/reviewcode_data/r2_sym256_qtable
PY=/root/autodl-tmp/order_env/bin/python
LOG=logs/r2_20261215
mkdir -p "$LOG"
echo "$(date -Is) WAIT_ORDER_AND_TRANSFER"
for attempt in $(seq 1 2880); do
    if [ -f r2_20261215/cloud_order_post_done.txt ] && [ -f "$DATA/TRANSFER_DONE" ]; then break; fi
    sleep 60
done
test -f r2_20261215/cloud_order_post_done.txt
test -f "$DATA/TRANSFER_DONE"
test -f /root/autodl-tmp/order_env/READY.json
for seed in 1 2 3; do
    name="r2_symtab_freqnet_s${seed}"
    if [ -f "checkpoints/$name/done.json" ]; then continue; fi
    echo "$(date -Is) START $name"
    "$PY" -u r2_20261215/train_symmetric_baseline.py --method freqnet \
        --seed "$seed" --data "$DATA" --name "$name" \
        >> "$LOG/train_${name}.log" 2>&1
    test -f "checkpoints/$name/done.json"
    echo "$(date -Is) TRAIN_DONE $name"
done
date -Is > r2_20261215/cloud_symmetric_freqnet_done.txt

