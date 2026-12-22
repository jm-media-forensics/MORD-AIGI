#!/bin/bash
# Original (mild) protocol: NPR seeds 2 and 3 with the command of the seed-100 model
# (~/workspace/FPCA/checkpoints/npr_sdv4_paired_mild), then all nine original-protocol
# models dumped in ONE run (same noise realisation) and all pair controls recomputed.
# Pre-registration: results/prereg_npr_mild_seeds.md. Finished runs are skipped on restart.
# Usage: cd ~/reviewcode && setsid nohup bash run_npr_mild_seeds.sh > logs/run_npr_mild_seeds.log 2>&1 &
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
C=$HOME/reviewcode/checkpoints
DATA=$HOME/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out/
NPR100=$HOME/workspace/FPCA/checkpoints/npr_sdv4_paired_mild/model_epoch_last.pth
O=logits/table5_pool_mild_all
ts() { date '+%F %T'; }

for s in 2 3; do
  n=npr_mild_s$s
  if [ ! -f $C/$n/model_epoch_last.pth ]; then
    echo "$(ts) train $n"
    $PY train_npr_seed.py --seed $s --name $n --dataroot $DATA --classes stable_diffusion_v_1_4 \
      --batch_size 32 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset mild \
      --checkpoints_dir $C > logs/$n.log 2>&1 || { echo "$(ts) FAILED $n"; exit 1; }
  fi
done

echo "$(ts) dump all original-protocol models in one run"
M="--model npr:npr_s100:$NPR100"
for s in 2 3; do M="$M --model npr:npr_s$s:$C/npr_mild_s$s/model_epoch_last.pth"; done
for s in 1 2 3; do for b in bcpr pid; do M="$M --model $b:${b}_s$s:$C/${b}_s$s/model_last.pth"; done; done
$PY dump_logits.py --test_root /mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test \
  --cap 800 $M --out_dir $O > logs/npr_mild_dump.log 2>&1 || { echo "$(ts) FAILED dump"; exit 1; }

echo "$(ts) fuse"
P=""
for s in 1 2 3; do P="$P --pair bcpr_s$s+pid_s$s"; done
for b in pid bcpr; do P="$P --pair ${b}_s1+${b}_s2 --pair ${b}_s1+${b}_s3 --pair ${b}_s2+${b}_s3"; done
P="$P --pair npr_s100+npr_s2 --pair npr_s100+npr_s3 --pair npr_s2+npr_s3"
P="$P --pair pid_s1+npr_s100 --pair pid_s2+npr_s2 --pair pid_s3+npr_s3"
P="$P --pair bcpr_s1+npr_s100 --pair bcpr_s2+npr_s2 --pair bcpr_s3+npr_s3"
F=""; for f in npr_s100 npr_s2 npr_s3 bcpr_s1 bcpr_s2 bcpr_s3 pid_s1 pid_s2 pid_s3; do F="$F $O/$f.npz"; done
$PY fuse_pairs.py --npz $F $P --out results/pairs_mild_all > logs/npr_mild_fuse.log 2>&1 || { echo "$(ts) FAILED fuse"; exit 1; }
echo "$(ts) all done"
