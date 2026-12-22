#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/reviewcode
exec 10>/tmp/reviewcode_npr_cap512_pilot.lock
flock -n 10 || exit 1
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/r2_sym_cap512_crop256_qtable
OUT=logits/r2_npr_cap512_s1
LOG=logs/r2_20261215
NAME=r2_symcap512_npr_s1
mkdir -p "$OUT" "$LOG"

# FreqNet's latest completed epoch is saved before this runner is launched.
# The baseline parent has been retired while its waiting follow-up jobs stay paused.
continue_baselines() {
    nohup bash r2_20261215/run_symmetric_baselines.sh \
        >> "$LOG/run_symmetric_baselines.log" 2>&1 < /dev/null &
}
trap continue_baselines EXIT
while pgrep -f '[t]rain_symmetric_baseline.py.*--name r2_symtab_freqnet_s1' >/dev/null; do sleep 2; done
if [ ! -f "checkpoints/$NAME/done.json" ]; then
    "$PY" -u r2_20261215/train_symmetric_baseline.py --method npr --seed 1 \
        --data "$DATA" --name "$NAME" > "$LOG/train_${NAME}.log" 2>&1
fi
# One paired pass gives NPR and both MORD branches identical perturbations.
"$PY" -u r2_20261215/eval_symmetric_baselines.py --test_root "$DATA/test" --cap 800 \
    --batch_size 16 --num_workers 4 \
    --model npr:r2_symcap512_npr_s1:checkpoints/r2_symcap512_npr_s1/model_epoch_last.pth \
    --model bcpr:r2_symcap512_bcpr_s1:checkpoints/r2_symcap512_aggr_bcpr_s1/model_last.pth \
    --model pid:r2_symcap512_pid_s1:checkpoints/r2_symcap512_aggr_pid_s1/model_last.pth \
    --out_dir "$OUT" > "$LOG/eval_npr_cap512_s1.log" 2>&1
"$PY" method_family_table.py --dir "$OUT" \
    --method NPR=r2_symcap512_npr_s1 \
    --method BCPR=r2_symcap512_bcpr_s1 --method PiD=r2_symcap512_pid_s1 \
    --method MORD=r2_symcap512_bcpr_s1+r2_symcap512_pid_s1 \
    > results/r2_20261215/npr_mord_cap512_seed1.md
date -Is > results/r2_20261215/npr_mord_cap512_seed1_done.txt
