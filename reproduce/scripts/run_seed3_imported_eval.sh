#!/usr/bin/env bash
# Evaluate the seed-3 checkpoints trained on the second server (copied 2026-10-27).
# GenImage: release the waiting finish_genimage_split_after_s2.sh via its transfer marker.
# UFD/Self-Synthesis: run_progan_independent.sh with SEEDS=3 (training is skipped because
# done.json exists), started after the GenImage evaluation so the two do not share the GPU.
set -euo pipefail
cd ~/reviewcode
R=results/genimage_clean_independent
(cd checkpoints && md5sum genimage_clean_{bcpr,pid}_s3/model_last.pth) > $R/seed3_transfer_complete
echo "$(date '+%F %T') marker written; waiting for GenImage seed-3 evaluation"
while [ ! -s $R/seed_summary.md ]; do
  pgrep -f finish_genimage_split_after_s2.sh > /dev/null || { echo "waiter ended without a summary" >&2; exit 1; }
  sleep 30
done
echo "$(date '+%F %T') GenImage done; evaluating ProGAN seed 3"
SEEDS=3 bash run_progan_independent.sh
echo "$(date '+%F %T') all done"
