#!/bin/bash
# Checklist 2.4: evaluate the six separately trained branches on the Table 5 pool and
# compare same-seed MORD pairs, same-order pairs and cross-seed pairs.
# Usage: cd ~/reviewcode && setsid nohup bash run_seed_eval.sh > logs/run_seed_eval.log 2>&1 &
set -e
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
O=logits/table5_pool_cap800
M=""
for s in 1 2 3; do for b in bcpr pid; do
  M="$M --model $b:${b}_s$s:checkpoints/${b}_s$s/model_last.pth"
done; done
$PY dump_logits.py --test_root /mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test \
    --cap 800 $M --out_dir $O

P=""
for s in 1 2 3; do P="$P --pair bcpr_s$s+pid_s$s"; done                                   # MORD per seed
for b in pid bcpr; do P="$P --pair ${b}_s1+${b}_s2 --pair ${b}_s1+${b}_s3 --pair ${b}_s2+${b}_s3"; done  # same orde
P="$P --pair bcpr_s1+pid_s2 --pair bcpr_s2+pid_s3 --pair bcpr_s3+pid_s1"                   # cross seed
for s in 1 2 3; do P="$P --pair pid_s$s+npr --pair bcpr_s$s+npr"; done                    # other residual
$PY fuse_pairs.py --npz $O/bcpr_s1.npz $O/bcpr_s2.npz $O/bcpr_s3.npz $O/pid_s1.npz $O/pid_s2.npz \
    $O/pid_s3.npz $O/npr.npz $P --out results/pairs_seeds
echo "all done"
