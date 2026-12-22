# reviewcode — code for the INS-D-26-11588 major revision

## UFD / Self-Synthesis independent ProGAN branches

`run_progan_independent.sh` trains BCPR and PiD in separate processes for each
seed, one GPU job at a time. Both branches use the original clean ProGAN
`car,cat,chair,horse` recipe through `train_progan_branch.py`; the same pair is
evaluated on UFD and Self-Synthesis by `ufd_ci.py`. Results go to
`results/progan_independent/`, including `seed_summary.md` with mean and sample
standard deviation across training seeds. The existing UFD paper tables still
use the original joint seed-100 checkpoint until these results are reviewed.

```bash
cd ~/reviewcode
SEEDS='1 2 3' bash run_progan_independent.sh
```

The original training loop uses `range(last_epoch, niter)` with default
`last_epoch=-1`; `--niter 50` therefore executes 51 indexed passes (-1 through
49). This workflow preserves that behavior for comparison with the paper
checkpoint. Check the original training log before describing the number of
passes in the revision.

## Clean GenImage main-table seeds 1–3

`run_genimage_clean_independent.sh` trains BCPR and PiD separately for each seed
on the 5,400-real/5,400-generated SDv1.4 subset in `dataset_out`. It uses the
main-table clean recipe (batch 64, lr 0.001, `niter=200`, tile + crop, no
degradation augmentation), then evaluates each same-seed pair on all eight
GenImage test generators with `ufd_ci.py --sets genimage`. Outputs go to
`results/genimage_clean_independent/`. These are distinct from the already
completed `bcpr_s1..3`/`pid_s1..3` robustness-mild checkpoints.

On lab server 29, `queue_genimage_after_progan_s2.sh` is waiting for the
ProGAN seed-2 training and evaluation pipeline to finish successfully. It
checks that both ProGAN branch checkpoints and its evaluation JSON exist
before starting the clean GenImage runs. If ProGAN fails, the queue exits
without starting GenImage. The queue log is
`logs/queue_genimage_after_progan_s2.log`.

Lives at `~/reviewcode` on lab server 29 (local copy: `reviewcode/`). It only imports the
original code in `~/MORD-AIGI` (override with `MORD_REPO=...`) and never modifies it.
Python: `~/anaconda3/envs/npr/bin/python` (torch 2.4.1, has `clip`, `tensorboardX`).

| Checklist | File | What it does |
|---|---|---|
| 0.3 | `train_branch.py` | Trains ONE branch (`--branch bcpr` or `--branch pid`) with its own `--seed`, optimizer and checkpoint (`./checkpoints/<name>/model_last.pth`). Same data, mild augmentation, paired loss, Adam schedule and epoch loop as `train_robust_paired.py`; no checkpoint selection (final weights). |
| 0.3 | `branch_model.py` | Single-branch model built from the original `networks/resnet.py`; parameter names identical to the two-branch model. Checked: on the joint mild checkpoint the single branches give exactly the same logits as columns 0 / 1 of the two-branch model. |
| 0.3 | `combine_branches.py` | Any BCPR + any PiD (single-branch or half of a two-branch checkpoint) -> one regular MORD checkpoint usable by `eval_mord_all.py` / `predict_mord.py`. |
| (old) | `train_mord_seed.py` | Joint two-branch training with a chosen seed (superseded by `train_branch.py`). |
| 0.4 | `dump_logits.py` | Per-image logits of MORD (both branches), NPR and UnivFD on the Table 5 pool (8 GenImage generators x 800 per class), clean + 11 perturbations. Each image is perturbed once and the same perturbed image goes to every model, then each model's own preprocessing. |
| 0.5 | `fuse_pairs.py` | Probability-averaging fusion of any two branches; Acc / AP / gain over the better single branch / error-set Jaccard / oracle, per condition and averaged over the 11 perturbations with paired stratified bootstrap 95% CIs. |
| 0.6 | `selfcheck.py`, `run_selfcheck.sh` | Checks that the pipeline reproduces the submitted Table 5 (MORD) and Fig. 6 (NPR, UnivFD) numbers. |

| 1.x | `jpeg_stats.py` | Storage statistics of a GenImage split (format, estimated JPEG QF, chroma subsampling, size). |
| 1.x | `make_encoded_sets.py` | Encoding-matched copies for the R1-6 control in `/mnt/data/reviewcode_data/encctrl/{v1,v3}`: v1 = generated images saved as JPEG with the exact quantization tables + subsampling of a randomly paired real image (reals untouched); v3 = both classes resized (short side 256, bicubic), center-cropped 256, JPEG QF 95 4:2:0. |
| 1.x | `run_encctrl.sh` | Build v1/v3 -> pre-check existing models on them -> retrain BCPR, PiD (seed 1) and NPR per variant -> evaluate + fuse (`results/encctrl_{v1,v3}.md`). |
| R1-5 | `eig_stability.py`, `run_eig.sh` | Re-evaluates the paper checkpoint on UFD / Self-Synthesis with eigenvector sign flips, float64 eigh, or covariance jitter (`results/eig/`). |
| R1-7 | `latency.py --univfd <fc.pth>` | Parameter counts and GPU/CPU latency incl. the BCPR residual alone and UnivFD. |
| R1-10 | `bcpr_variant_prep.py`, `run_bcpr_variants.sh`, `bcpr_variant_summary.py` | BCPR variants (q_v, sigma', image-level / fixed PCA basis) trained with `train_branch.py --bcpr_*` in the format-matched aggressive setting (`results/bcpr_variants.md`). `bcpr_residual_cfg` in `branch_model.py` equals the original residual exactly for the default config. |
| R1-9 | `comp_rj.py` | Pearson r / error Jaccard of the two branches of a checkpoint on a 0_real/1_fake folder. |

0.1 uses the existing Table 5 protocol as is; 0.2 (seeding baseline noise) was dropped.

## Commands

```bash
cd ~/reviewcode
bash run_selfcheck.sh 800                 # 0.6, ~1 h

# 2.3: separately trained branches, seed s (PiD ~68 s/epoch on the 4070 SUPER)
for b in bcpr pid; do
python train_branch.py --branch $b --seed 1 --name ${b}_s1 \
    --dataroot ~/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out/ \
    --classes stable_diffusion_v_1_4 --batch_size 64 --lr 0.0004 --niter 50 \
    --cropSize 224 --aug_preset mild
done

# evaluate any combination: each branch is its own model
python dump_logits.py --test_root /mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test \
    --model bcpr:bcpr_s1:checkpoints/bcpr_s1/model_last.pth \
    --model pid:pid_s1:checkpoints/pid_s1/model_last.pth \
    --model pid:pid_s2:checkpoints/pid_s2/model_last.pth --out_dir logits/table5_pool_cap800
python fuse_pairs.py --npz logits/table5_pool_cap800/{bcpr_s1,pid_s1,pid_s2}.npz \
    --pair bcpr_s1+pid_s1 --pair pid_s1+pid_s2 --out results/pairs_seeds
```

## Checkpoints used

| Tag | Path |
|---|---|
| mord_s1 | `~/workspace/FPCA/checkpoints/cfpr_sdv4_paired_mild/model_epoch_last.pth` |
| npr | `~/workspace/FPCA/checkpoints/npr_sdv4_paired_mild/model_epoch_last.pth` |
| univfd | `~/workspace/FPCA/checkpoints/univfd_genimage_mild_cont/fc_last.pth` |

If the self-check shows NPR / UnivFD not matching Fig. 6, try `model_best.pth` / `fc_best.pth`.
