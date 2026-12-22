#!/bin/bash
# FC-head fusion baseline on the final-epoch branches (GenImage, then UniversalFakeDetect).
cd ~/reviewcode
PY=~/anaconda3/envs/npr/bin/python
NC=~/workspace/NPR-DeepfakeDetection-main2/checkpoints
$PY fc_head.py --set genimage --ckpt $NC/stable_diffusion_v_1_42026_01_02_16_03_27new/model_epoch_last.pth \
  --npz results/ufd_ci/table4_genimage.npz --epochs 20 > logs/fc_head_genimage.log 2>&1
tail -3 logs/fc_head_genimage.log
$PY fc_head.py --set ufd --ckpt $NC/4class-resnet-car-cat-chair-horse-usetwomodelbig0.13New/model_epoch_last.pth \
  --npz results/ufd_ci/last_epoch_ufd.npz --epochs 3 > logs/fc_head_ufd.log 2>&1
tail -3 logs/fc_head_ufd.log
echo "fc head done"
