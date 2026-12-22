#!/bin/bash
# Checklist 0.6: dump the three mild models on the Table 5 pool, fuse, compare with the
# submitted numbers.  Usage: bash run_selfcheck.sh [cap]   (cap 800 = full Table 5 pool)
set -e
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
CAP=${1:-800}
OUT=logits/table5_pool_cap${CAP}
$PY dump_logits.py --test_root /mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test --cap $CAP \
    --model mord:mord_s1:~/workspace/FPCA/checkpoints/cfpr_sdv4_paired_mild/model_epoch_last.pth \
    --model npr:npr:~/workspace/FPCA/checkpoints/npr_sdv4_paired_mild/model_epoch_last.pth \
    --model univfd:univfd:~/workspace/FPCA/checkpoints/univfd_genimage_mild_cont/fc_last.pth \
    --out_dir $OUT
$PY fuse_pairs.py --npz $OUT/mord_s1.npz $OUT/npr.npz $OUT/univfd.npz \
    --pair mord_s1.bcpr+mord_s1.pid --pair mord_s1.pid+npr --pair mord_s1.bcpr+npr \
    --pair mord_s1.pid+univfd --pair mord_s1.bcpr+univfd \
    --out results/pairs_table5_cap${CAP}
$PY selfcheck.py --pairs results/pairs_table5_cap${CAP}.json --mord_tag mord_s1
