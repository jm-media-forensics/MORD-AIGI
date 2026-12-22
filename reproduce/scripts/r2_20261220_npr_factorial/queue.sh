#!/usr/bin/env bash
# EXP-24 (2026-12-20, exploratory, single seed): NPR in the raw-encoding / resize-256 /
# clean-only cell of the EXP-04 factorial (MORD 87.19 +- 1.72, seed 1 = per-seed value).
# Same 10,800 training images, Resize(256)+crop 224, 50 epochs, lr 4e-4, final checkpoint,
# same 12,800 clean test identities. NPR keeps its own recipe (batch 32). Preset "clean":
# the second view equals the clean view, so the model sees only clean images.
set -euo pipefail
cd /home/ubuntu/reviewcode
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
RAW=/home/ubuntu/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out
RAWVAL=/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/val
RAWTEST=/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test
C=/home/ubuntu/reviewcode/checkpoints
D=/home/ubuntu/reviewcode/r2_20261220_npr_factorial
LOG=$D/logs
mkdir -p "$LOG" "$D/raw_root"
[ -e "$D/raw_root/train" ] || ln -s "$RAW/train" "$D/raw_root/train"
[ -e "$D/raw_root/val" ] || ln -s "$RAWVAL" "$D/raw_root/val"
ts() { date '+%F %T'; }

n=r2_fact_raw_clean_npr_s1
if [ ! -f "$C/$n/done_exp24.txt" ]; then
    echo "$(ts) START $n"
    $PY train_npr_seed.py --seed 1 --name $n --dataroot "$D/raw_root/" \
        --classes stable_diffusion_v_1_4 --batch_size 32 --lr 0.0004 --niter 50 \
        --cropSize 224 --aug_preset clean --checkpoints_dir "$C" > "$LOG/train_$n.log" 2>&1
    test -f "$C/$n/model_epoch_last.pth"
    date -Is > "$C/$n/done_exp24.txt"
fi
echo "$(ts) eval"
$PY dump_logits.py --test_root "$RAWTEST" --cap 800 --conditions clean \
    --model npr:$n:$C/$n/model_epoch_last.pth \
    --out_dir logits/r2_factor_raw_npr > "$LOG/eval_raw.log" 2>&1
$PY "$D/summary.py" > "$LOG/summary.log" 2>&1
date -Is > "$D/ALL_DONE.txt"
echo "$(ts) ALL DONE"
