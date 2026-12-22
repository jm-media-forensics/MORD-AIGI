#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/reviewcode
exec 10>/tmp/reviewcode_symmetric_cap512_pilot.lock
flock -n 10 || exit 1
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/r2_sym_cap512_crop256_qtable
LOG=logs/r2_20261215
BASELINE_PID=243756
OUT=logits/r2_symcap512_s1
mkdir -p "$LOG" "$OUT" results/r2_20261215

# The baseline parent is waiting for its current NPR training subprocess.
# Let that subprocess finish, evaluate NPR, then insert this pilot before FreqNet.
resume_baselines() { kill -CONT "$BASELINE_PID" 2>/dev/null || true; }
trap resume_baselines EXIT
kill -STOP "$BASELINE_PID"
for attempt in $(seq 1 720); do
    if [ -f checkpoints/r2_symtab_npr_s1/done.json ]; then break; fi
    if ! pgrep -f '[t]rain_symmetric_baseline.py.*--name r2_symtab_npr_s1' >/dev/null; then
        echo 'NPR ended before its completion marker' >&2
        exit 1
    fi
    sleep 30
done
test -f checkpoints/r2_symtab_npr_s1/done.json
while pgrep -f '[t]rain_symmetric_baseline.py.*--name r2_symtab_npr_s1' >/dev/null; do sleep 2; done
BASEOUT=logits/r2_symmetric_baselines
mkdir -p "$BASEOUT"
if [ ! -f "$BASEOUT/r2_symtab_npr_s1.npz" ]; then
    "$PY" -u r2_20261215/eval_symmetric_baselines.py \
        --test_root /mnt/data/reviewcode_data/r2_sym256_qtable/test --cap 800 \
        --batch_size 16 --num_workers 4 \
        --model npr:r2_symtab_npr_s1:checkpoints/r2_symtab_npr_s1/model_epoch_last.pth \
        --out_dir "$BASEOUT" > "$LOG/eval_r2_symtab_npr_s1.log" 2>&1
fi
"$PY" method_family_table.py --dir "$BASEOUT" --method NPR=r2_symtab_npr_s1 \
    > results/r2_20261215/r2_symtab_npr_s1.md

for attempt in $(seq 1 720); do
    if [ -f "$DATA/manifest.json" ]; then break; fi
    if ! pgrep -f '[m]ake_symmetric_cap512.py' >/dev/null; then
        echo 'Cap512 data builder ended before its completion manifest' >&2
        exit 1
    fi
    sleep 30
done
test -f "$DATA/manifest.json"
for branch in bcpr pid; do
    name="r2_symcap512_aggr_${branch}_s1"
    if [ ! -f "checkpoints/$name/done.json" ]; then
        echo "$(date -Is) START $name"
        "$PY" -u r2_20261215/train_branch_resumable.py \
            --branch "$branch" --seed 1 --name "$name" \
            --dataroot "$DATA" --val_dir "$DATA/val/stable_diffusion_v_1_4" \
            --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 \
            --niter 50 --cropSize 224 --aug_preset aggressive --num_threads 8 --save_every 0 \
            > "$LOG/train_${name}.log" 2>&1
        echo "$(date -Is) TRAIN_DONE $name"
    fi
done
"$PY" -u r2_20261215/eval_symmetric_baselines.py --test_root "$DATA/test" --cap 800 \
    --batch_size 32 --num_workers 4 \
    --model bcpr:r2_symcap512_bcpr_s1:checkpoints/r2_symcap512_aggr_bcpr_s1/model_last.pth \
    --model pid:r2_symcap512_pid_s1:checkpoints/r2_symcap512_aggr_pid_s1/model_last.pth \
    --out_dir "$OUT" > "$LOG/eval_symcap512_s1.log" 2>&1
for branch in bcpr pid; do
    ln -sfn "/home/ubuntu/reviewcode/logits/r2_symtab_aggr_s123/r2_symtab_${branch}_s1.npz" \
        "$OUT/r2_symtab_${branch}_s1.npz"
done
"$PY" method_family_table.py --dir "$OUT" \
    --method BCPR_cap512=r2_symcap512_bcpr_s1 \
    --method PiD_cap512=r2_symcap512_pid_s1 \
    --method MORD_cap512=r2_symcap512_bcpr_s1+r2_symcap512_pid_s1 \
    --method MORD_stretch256=r2_symtab_bcpr_s1+r2_symtab_pid_s1 \
    > results/r2_20261215/symmetric_cap512_seed1.md
date -Is > results/r2_20261215/symmetric_cap512_seed1_done.txt
echo "$(date -Is) cap512 pilot completed"
