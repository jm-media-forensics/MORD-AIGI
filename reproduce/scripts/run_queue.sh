#!/bin/bash
# Overnight queue (2026-10-20): aggressive seeds -> V1 mild seeds -> inference batch B.
# Usage: cd ~/reviewcode && setsid nohup bash run_queue.sh > logs/run_queue.log 2>&1 &
cd ~/reviewcode
mkdir -p logs
ts() { date '+%F %T'; }
echo "$(ts) [queue] aggressive seeds";  bash run_aggr_seeds.sh > logs/run_aggr_seeds.log 2>&1
echo "$(ts) [queue] V1 mild seeds";     bash run_v1_seeds.sh   > logs/run_v1_seeds.log   2>&1
if [ -f run_batch_b.sh ]; then
  echo "$(ts) [queue] inference batch B"; bash run_batch_b.sh > logs/run_batch_b.log 2>&1
else
  echo "$(ts) [queue] run_batch_b.sh missing, skipped"
fi
echo "$(ts) [queue] all done"
