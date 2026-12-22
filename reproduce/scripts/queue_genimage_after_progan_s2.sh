#!/usr/bin/env bash
# Wait for the currently running ProGAN seed-2 pipeline to finish successfully,
# then start the clean GenImage seed-1/2/3 pipeline on the same GPU.
set -euo pipefail
cd "$(dirname "$0")"
: "${WAIT_PID:?Set WAIT_PID to the existing ProGAN seed-2 runner PID}"
mkdir -p logs
echo "$(date '+%F %T') waiting for ProGAN seed-2 runner PID $WAIT_PID"
while ! grep -q ' complete$' logs/run_progan_seed2.log; do
  if ! kill -0 "$WAIT_PID" 2>/dev/null; then
    echo "ProGAN seed-2 runner exited without completion; GenImage not started" >&2
    exit 1
  fi
  sleep 30
done
test -s checkpoints/progan_bcpr_s2/done.json
test -s checkpoints/progan_pid_s2/done.json
test -s results/progan_independent/independent_s2.json
echo "$(date '+%F %T') ProGAN seed 2 complete; starting clean GenImage seeds 1-3"
exec bash run_genimage_clean_independent.sh
