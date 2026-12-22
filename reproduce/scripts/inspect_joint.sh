#!/bin/bash
R=~/workspace/NPR-DeepfakeDetection-main2
cd $R || exit 1
echo "== resnet.py"; ls -l --time-style=long-iso networks/*.py train.py data/datasets.py; cat networks/resnet.py
echo "== base_model.py"; cat networks/base_model.py
echo "== ckpt dirs with log"; ls -d checkpoints/*/ | grep -v 4class | head -40
