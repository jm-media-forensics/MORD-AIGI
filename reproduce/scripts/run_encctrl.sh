#!/bin/bash
# Encoding-shortcut control (R1-6). Variants as arguments (default "v1 v3"), e.g. bash run_encctrl.sh v5
#   1. build the encoded copies                       (make_encoded_sets.py)
#   2. pre-check: existing models on the encoded test pools, no retraining
#   3. retrain BCPR, PiD (train_branch.py, seed 1) and NPR on each variant
#   4. evaluate the retrained models on their own variant and fuse
# Finished steps are skipped on restart.
# Usage: cd ~/reviewcode && setsid nohup bash run_encctrl.sh [variants] > logs/run_encctrl.log 2>&1 &
VARIANTS=${@:-v1 v3}
cd ~/reviewcode
mkdir -p logs
PY=~/anaconda3/envs/npr/bin/python
DATA=/mnt/data/reviewcode_data/encctrl
C=$HOME/reviewcode/checkpoints
ts() { date '+%F %T'; }

for v in $VARIANTS; do
  if [ ! -f $DATA/$v/manifest.json ]; then
    echo "$(ts) build $v"
    $PY make_encoded_sets.py --variant $v --out $DATA/$v > logs/encctrl_build_$v.log 2>&1 || exit 1
  fi
done

for v in $VARIANTS; do                                   # 2. pre-check with the existing models
  if [ ! -f logs/encctrl_precheck_$v.done ]; then
    echo "$(ts) precheck $v"
    $PY dump_logits.py --test_root $DATA/$v/test --cap 800 \
      --model mord:mord_joint:$HOME/workspace/FPCA/checkpoints/cfpr_sdv4_paired_mild/model_epoch_last.pth \
      --model bcpr:bcpr_s1:$C/bcpr_s1/model_last.pth --model pid:pid_s1:$C/pid_s1/model_last.pth \
      --model npr:npr:$HOME/workspace/FPCA/checkpoints/npr_sdv4_paired_mild/model_epoch_last.pth \
      --out_dir logits/encctrl_$v > logs/encctrl_precheck_$v.log 2>&1 && touch logs/encctrl_precheck_$v.done
  fi
done

COMMON="--classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 --cropSize 224 --aug_preset mild --num_threads 8"
for v in $VARIANTS; do                                   # 3. retrain on the encoded data
  for b in bcpr pid; do
    n=${b}_enc${v}_s1
    if [ ! -f $C/$n/done.json ]; then
      echo "$(ts) train $n"
      $PY train_branch.py --branch $b --seed 1 --name $n --dataroot $DATA/$v/ \
        --val_dir $DATA/$v/val/stable_diffusion_v_1_4 $COMMON > logs/$n.log 2>&1
    fi
  done
  n=npr_enc${v}
  if [ ! -f $C/$n/model_epoch_last.pth ]; then
    echo "$(ts) train $n"
    $PY ~/MORD-AIGI/NPR/train_npr_paired.py --name $n --dataroot $DATA/$v/ --classes stable_diffusion_v_1_4 \
      --lr 0.0004 --niter 50 --cropSize 224 --aug_preset mild --checkpoints_dir $C > logs/$n.log 2>&1
  fi
done

for v in $VARIANTS; do                                   # 4. evaluate retrained models + fuse
  echo "$(ts) eval $v"
  $PY dump_logits.py --test_root $DATA/$v/test --cap 800 \
    --model bcpr:bcpr_enc${v}:$C/bcpr_enc${v}_s1/model_last.pth \
    --model pid:pid_enc${v}:$C/pid_enc${v}_s1/model_last.pth \
    --model npr:npr_enc${v}:$C/npr_enc${v}/model_epoch_last.pth \
    --out_dir logits/encctrl_$v > logs/encctrl_eval_$v.log 2>&1
  L=logits/encctrl_$v
  $PY fuse_pairs.py --npz $L/mord_joint.npz $L/bcpr_s1.npz $L/pid_s1.npz $L/npr.npz \
      $L/bcpr_enc${v}.npz $L/pid_enc${v}.npz $L/npr_enc${v}.npz \
      --pair mord_joint.bcpr+mord_joint.pid --pair bcpr_s1+pid_s1 --pair pid_s1+npr \
      --pair bcpr_enc${v}+pid_enc${v} --pair pid_enc${v}+npr_enc${v} --pair bcpr_enc${v}+npr_enc${v} \
      --out results/encctrl_$v > logs/encctrl_fuse_$v.log 2>&1
done
echo "$(ts) all done"
