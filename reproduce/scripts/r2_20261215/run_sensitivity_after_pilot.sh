#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/reviewcode
PY=/home/ubuntu/anaconda3/envs/npr/bin/python
LOG=/home/ubuntu/reviewcode/logs/r2_20261215
DATA=/mnt/data/reviewcode_data/encctrl/v1
mkdir -p "$LOG"

# Keep the single GPU dedicated to the already-running symmetric pilot first.
for attempt in $(seq 1 720); do
    if [ -f results/r2_sym_aggr_s1.json ]; then break; fi
    if ! pgrep -f '[r]un_symmetric_pilot.sh' >/dev/null; then
        echo "Symmetric pilot stopped before producing results; sensitivity queue halted" >&2
        exit 1
    fi
    sleep 60
done
if [ ! -f results/r2_sym_aggr_s1.json ]; then
    echo "Timed out waiting for symmetric pilot" >&2
    exit 1
fi

variants=(qv005 noqv sp_equal pca_image pca_fixed)
for seed in 2 3; do
    for variant in "${variants[@]}"; do
        name="bcprv_${variant}_s${seed}"
        case "$variant" in
            qv005) option=(--bcpr_qv 0.05) ;;
            noqv) option=(--bcpr_no_quant_v) ;;
            sp_equal) option=(--bcpr_sigma_p 0.2 0.05 0.025) ;;
            pca_image) option=(--bcpr_basis image) ;;
            pca_fixed) option=(--bcpr_basis fixed --bcpr_fixed_V results/bcpr_fixed_V.json) ;;
        esac
        if [ ! -f "checkpoints/$name/done.json" ]; then
            "$PY" train_branch.py --branch bcpr --seed "$seed" --name "$name" \
                --dataroot "$DATA" --val_dir "$DATA/val/stable_diffusion_v_1_4" \
                --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 \
                --niter 50 --cropSize 224 --aug_preset aggressive --num_threads 8 \
                "${option[@]}" > "$LOG/train_${name}.log" 2>&1
        fi
    done

    models=()
    for variant in "${variants[@]}"; do
        tag="bcprv_${variant}_s${seed}"
        models+=(--model "bcpr:$tag:checkpoints/$tag/model_last.pth")
    done
    mkdir -p "logits/r2_variants_s${seed}"
    "$PY" dump_logits.py --test_root "$DATA/test" --cap 800 \
        "${models[@]}" --out_dir "logits/r2_variants_s${seed}" \
        > "$LOG/eval_variants_s${seed}.log" 2>&1
done

"$PY" r2_20261215/variant_sensitivity.py \
    --out results/r2_20261215/variant_sensitivity \
    > "$LOG/variant_summary.log" 2>&1
echo "Completed three-seed sensitivity at $(date -Is)"
