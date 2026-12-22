#!/bin/bash
# Summarize the v5 pre-check (models trained on the original data, tested on v5).
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
L=logits/encctrl_v5
grep -E "Acc:" logs/encctrl_precheck_v5.log | cut -c1-12,20-
$PY fuse_pairs.py --npz $L/mord_joint.npz $L/bcpr_s1.npz $L/pid_s1.npz $L/npr.npz \
    --pair mord_joint.bcpr+mord_joint.pid --pair bcpr_s1+pid_s1 --pair pid_s1+npr \
    --bootstrap 300 --out results/encctrl_v5_precheck 2>&1 | grep mean11
$PY class_acc.py --a logits/table5_pool_cap800 --b $L --tags mord_joint=mord_s1 bcpr_s1 pid_s1 npr \
    --conditions clean,blur_1.0,resize_0.5,jpeg_95
