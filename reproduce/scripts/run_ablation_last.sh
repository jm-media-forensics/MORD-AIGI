#!/bin/bash
# Final-epoch evaluation of the remaining UFD ablation checkpoints (block size k, w/o basis
# quantization), with the configuration each was trained with. Results: results/ablation_last/.
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
NC=~/workspace/NPR-DeepfakeDetection-main2/checkpoints
mkdir -p results/ablation_last
for spec in blockk=2:--bcpr_block:2 ablationk=8:--bcpr_block:8 blockis16:--bcpr_block:16 kequals32:--bcpr_block:32 \
            noVrounding:--bcpr_no_quant_v:; do
  IFS=: read d flag val <<< "$spec"
  [ -f results/ablation_last/$d.md ] || $PY ufd_ci.py --ckpt $NC/$d/model_epoch_last.pth $flag $val --tag $d --sets ufd \
    --bootstrap 200 --out_dir results/ablation_last > logs/ablation_last_$d.log 2>&1
  echo "$d $flag $val $(grep '^| BCPR' results/ablation_last/$d.md)"
done
