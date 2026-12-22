#!/usr/bin/env bash
# Three independent clean GenImage main-table runs (BCPR + PiD for each seed).
# Unlike the existing bcpr_s*/pid_s* checkpoints, these use no degradation
# augmentation, lr=0.001 and niter=200 on the 10,800-image SDv1.4 subset.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results/genimage_clean_independent checkpoints

PY=${PY:-$HOME/anaconda3/envs/npr/bin/python}
DATA=${GENIMAGE_DATA:-$HOME/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out}
CKPTS=${GENIMAGE_CKPTS:-$HOME/reviewcode/checkpoints}
TEST=${GENIMAGE_TEST_ROOT:-/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test}

test -d "$DATA/train/stable_diffusion_v_1_4/0_real"
test -d "$DATA/train/stable_diffusion_v_1_4/1_fake"
real_count=$(find "$DATA/train/stable_diffusion_v_1_4/0_real" -maxdepth 1 -type f | wc -l)
fake_count=$(find "$DATA/train/stable_diffusion_v_1_4/1_fake" -maxdepth 1 -type f | wc -l)
if [ "$real_count" -ne 5400 ] || [ "$fake_count" -ne 5400 ]; then
  echo "Expected 5,400 real and 5,400 fake training images; found $real_count and $fake_count" >&2
  exit 1
fi
for gen in Midjourney stable_diffusion_v_1_4 stable_diffusion_v_1_5 ADM Glide wukong VQDM biggan; do
  test -d "$TEST/$gen"
done
export GENIMAGE_TEST_ROOT="$TEST"

for seed in 1 2 3; do
  for branch in bcpr pid; do
    name="genimage_clean_${branch}_s${seed}"
    out="$CKPTS/$name"
    if [ -s "$out/model_last.pth" ] && [ -s "$out/done.json" ]; then
      echo "$(date '+%F %T') skip completed $name"
      continue
    fi
    echo "$(date '+%F %T') train $name"
    "$PY" train_progan_branch.py --branch "$branch" --seed "$seed" \
      --name "$name" --dataroot "$DATA" --classes stable_diffusion_v_1_4 \
      --batch_size 64 --delr_freq 10 --lr 0.001 --niter 200 \
      --cropSize 224 --checkpoints_dir "$CKPTS" \
      > "logs/$name.log" 2>&1
    test -s "$out/model_last.pth"
    test -s "$out/done.json"
  done

  echo "$(date '+%F %T') evaluate GenImage seed $seed"
  "$PY" ufd_ci.py --ckpt "$CKPTS/genimage_clean_bcpr_s${seed}/model_last.pth" \
    --pid_ckpt "$CKPTS/genimage_clean_pid_s${seed}/model_last.pth" \
    --tag "independent_s${seed}" --sets genimage --bootstrap 500 \
    --out_dir results/genimage_clean_independent \
    > "logs/genimage_clean_s${seed}_eval.log" 2>&1
done

"$PY" summarize_genimage_seeds.py --dir results/genimage_clean_independent \
  --out results/genimage_clean_independent/seed_summary.md
echo "$(date '+%F %T') GenImage clean seeds 1-3 complete"
