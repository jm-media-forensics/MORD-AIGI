#!/usr/bin/env bash
# Keep the GPU free for the active GenImage seed-2 run and its full evaluation.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results/wildrf_independent
WATCH_LOG=logs/finish_genimage_split_after_s2.log
GENIMAGE_JSON=results/genimage_clean_independent/independent_s2.json
echo "$(date '+%F %T') queued WildRF seed 1 behind GenImage seed 2 evaluation"
while true; do
  if [ -s "$GENIMAGE_JSON" ] &&
     grep -q 'seed 2 evaluated; waiting for imported seed-3 checkpoints' "$WATCH_LOG"; then
    break
  fi
  if ! pgrep -f '[f]inish_genimage_split_after_s2.sh' >/dev/null; then
    echo "GenImage seed-2 watcher stopped before successful evaluation" >&2
    exit 1
  fi
  sleep 30
done
echo "$(date '+%F %T') GenImage seed 2 evaluated; starting WildRF seed 1"
bash run_wildrf_independent_s1.sh
