# Reproducing the reported results

This folder documents every reported run of the paper: the image lists and splits,
the scripts that trained and evaluated each model with its seeds, and the per-image
predictions from which the reported statistics can be recomputed.

```text
reproduce/
  recompute.py     recomputes the manuscript tables from predictions/ (NumPy + scikit-learn)
  predictions/     per-image logits of every reported run (271 .npz files, INDEX.json)
  splits/          image lists, FM pairing and the manifests of the FM, SYM and development sets
  scripts/         the training, evaluation and analysis scripts as they were run
```

## Recompute the tables

```bash
python reproduce/recompute.py
```

No images, checkpoints or GPU are needed. The script recomputes 211 values of
Tables 3–13 and 16–20 and reports any value that differs from the manuscript at the
printed precision (none do).

The one exception is noted in the output. The noise rows of Table 8 (σ = 0.01, 0.02
and 0.05) and the 11-condition means of Table 9 depend on the random Gaussian noise.
The archived predictions for these two tables come from a later re-evaluation of the
same checkpoints in which the noise was redrawn. Every other row of Table 8 is
identical; the noise rows and Table 9 differ by at most 0.4 points.

Conventions, as in the evaluation code:

- a branch predicts "generated" when its logit is > 0;
- MORD predicts "generated" when the two branch logits sum to > 0 (the same decision
  as averaged probabilities > 0.5);
- AP uses float64 sigmoid probabilities (for MORD, their mean);
- mAcc and mAP are unweighted means over generators.

## Prediction files

Two layouts are used.

- **Clean benchmarks** (`clean_*`, `wildrf_seeds123`, `ablation_ufd`): per generator,
  `<name>__lb` (BCPR logits), `<name>__lp` (PiD logits) and `<name>__y` (labels). The
  image order is given by the lists `splits/test_{ufd,selfsyn,genimage,wildrf}.tsv.gz`:
  real images first, then generated ones, in the order of the evaluation loader.
- **Perturbation pools** (all other folders): `labels`, `gens`, `gen_names`, `paths`,
  `conditions`, `checkpoint` and one `logits_<condition>` array per condition. Paths
  are relative to the dataset roots below. The same perturbed image was given to every
  model; the arrays of different models are therefore paired image by image.

Dataset roots used in the paths:

| Prefix | Content |
|---|---|
| `generalization_test/` | UniversalFakeDetect (ForenSynths, DiffusionForensics) and Self-Synthesis test sets |
| `genimage_sdv14/` | GenImage SDv1.4 split (`val/`, `test/<generator>/`) |
| `genimage_sdv14_subset/` | the 5,400 + 5,400 SDv1.4 training subset |
| `wildrf/`, `wildrf256/` | WildRF, and its lossless 256 × 256 cache used for zero-shot transfer |
| `fm/` | output of `make_format_matched.py` (FM control) |
| `sym/` | output of `make_symmetric.py` (SYM control) |
| `generator_development/` | BigGAN development split and its evaluation pools |

## Splits

| File | Content |
|---|---|
| `test_ufd.tsv.gz`, `test_selfsyn.tsv.gz`, `test_genimage.tsv.gz`, `test_wildrf.tsv.gz` | full test sets of the clean benchmarks (label, path) |
| `train_genimage_sdv14_subset.tsv.gz` | the 5,400 real + 5,400 generated training images |
| `val_genimage_sdv14.tsv.gz` | the 600 + 600 validation images |
| `test_genimage_pool800.tsv.gz` | the perturbation test pool: first 800 real and 800 generated images per GenImage generator |
| `fm_pairing.tsv.gz` | each FM generated image and the real image whose JPEG tables it received |
| `fm_manifest.json`, `sym_manifest.json` | build manifests of the FM and SYM copies |
| `generator_development_manifest.json` | the BigGAN development split of the generator-disjoint check |

The FM and SYM copies are rebuilt with `make_format_matched.py` and
`make_symmetric.py` in the repository root. The public `make_symmetric.py` reproduces
the archived SYM images byte for byte; it is a cleaned copy of
`scripts/r2_20261215/make_symmetric_matched.py`.

## Scripts

`scripts/` contains the experiment scripts exactly as they were run, with one change:
the address, port and key path of a rented cloud GPU used for part of the revision
runs are replaced by `<cloud-host>`, `<port>` and `<cloud-ssh-key>`. Pure data-transfer
and shutdown helpers for that machine are omitted.

These scripts were written against the internal code base of the project, not
against the cleaned public code in the repository root:

- they import the original networks and training loop (`networks/resnet.py`,
  `train_robust_paired.py`, `eval_mord_all.py`) from `~/MORD-AIGI` (override with
  `MORD_REPO`);
- they contain absolute paths of our servers (`/home/ubuntu/...`, `/mnt/data/...`,
  `/root/...`);
- NPR, FreqNet and UnivFD were run from their official implementations, which are
  not redistributed here.

They therefore document what was run (configurations, seeds, checkpoint selection,
evaluation subsets and the analysis behind every number); the public scripts in the
repository root are the supported way to train and test MORD. `README_internal_notes.md`
is the working note of the revision code.

## Where each result comes from

Seeds: "s100" is the single run of the main tables; "s1–3" are the three additional
runs. All MORD branches are trained separately; MORD averages their probabilities.

| Manuscript | Protocol | Training / evaluation scripts (`scripts/`) | Seeds | Predictions (`predictions/`) |
|---|---|---|---|---|
| Tables 3–5, 7(a) | UFD / Self-Synthesis, clean | paper code of the first submission (public equivalent: `train_clean.py`); evaluation `ufd_ci.py --tag last_epoch` (`run_batch_b.sh`) | s100 | `clean_seed100/last_epoch_{ufd,selfsyn}.npz` |
| Table 6, 7(a) | GenImage, clean | paper code; evaluation `ufd_ci.py --tag table4` (`run_final.sh`) | s100 | `clean_seed100/table4_genimage.npz` |
| Table 7(b) | UFD / Self-Synthesis / GenImage, clean | `run_progan_independent.sh` (`train_progan_branch.py`), `run_genimage_clean_independent.sh`, `finish_genimage_split_after_s2.sh`; evaluation `ufd_ci.py` | s1–3 | `clean_seeds123/` |
| Table 8 | original encoding, mild augmentation | paper code (`train_robust_paired.py`, public `train_robust.py --aug_preset mild`); evaluation `dump_logits.py` (`run_seed_eval.sh`) | s100 | `table5_pool_cap800/mord_s1.npz` (columns: BCPR, PiD) |
| Table 8 text (seeds) | same | `train_branch.py --aug_preset mild`, NPR `run_npr_mild_seeds.sh` | s1–3 | `table5_pool_mild_all/` |
| Table 9 | same, NPR and UnivFD | official NPR / UnivFD code; `dump_logits.py`; timing `latency.py`, `fused_latency.py` | s100 | `table5_pool_cap800/{npr,univfd_best}.npz` |
| Sec. 4.5: WildRF Jaccard (0.23–0.32) | first-round WildRF checkpoint (epoch 94), all 2,503 test images | `r2_20261223_wildrf_full/ufd_ci_full.py` (see `NOTE.md`) | seed 100 | `wildrf_r1_joint/` |
| Table 10 | WildRF, within-benchmark, all 2,503 test images | `run_wildrf_resize_seeds.sh` (`wild_resize.py train`, epoch selection by validation MORD AP with `wild_resize.py scan`); test evaluation `r2_20261223_wildrf_full/run.sh` (`ufd_ci_full.py`, which also reads the `.jfif` Twitter images; see its `NOTE.md`); summary `seed_summary_full.py`, `mean_ci_full.py` | s1–3 | `wildrf_seeds123/` |
| Table 11 (FM) | FM, aggressive augmentation | data `make_encoded_sets.py` (v1 = FM); `run_v1_aggr.sh`, `run_aggr_seeds.sh` (`train_branch.py --aug_preset aggressive`), `train_npr_seed.py`, `train_freqnet_seed.py`, `train_univfd_aggr.py`; evaluation `dump_logits.py` | s1–3 (the first NPR run used seed 100) | `encctrl_v1_aggr/` (`*_encv1agg.npz` is seed 1) |
| Table 11 (SYM) | SYM, aggressive augmentation | data `r2_20261215/make_symmetric_matched.py`; `r2_20261215/run_symmetric_baselines.sh` (`train_branch_resumable.py`, `train_symmetric_baseline.py`, `train_symmetric_univfd.py`, `eval_symmetric_baselines.py`) | s1–3 | `r2_symmetric_baselines/` |
| Table 12 (FM) | FM pairs | `fuse_pairs.py`, `r2_20261215/paired_comparisons.py` | s1–3 | `encctrl_v1_aggr/` |
| Table 12 (SYM, post hoc) | SYM pairs | `r2_20261215/bcpr_npr_fusion.py`; same-seed and two-seed pairs recomputed in `recompute.py` | s1–3 | `r2_symmetric_baselines/` |
| Table 13, settings 1–2 (and branch drops) | original / FM, native crop | `r2_20261219_v1_native/`, `r2_20261219_native_s23/`, `r2_20261218_resize_ablation/` | s1–3 | `native_crop/` |
| Table 13, settings 3–6: encoding × augmentation (interaction) | original / FM, resize 256 | `r2_20261215/run_r2_followups*.sh`, `r2_20261215/factorial_summary.py` | s1–3 | `r2_factor_raw/`, `r2_factor_v1_clean/`, `encctrl_v1_aggr/` |
| Table 14 | FM, composed perturbations | `run_composed3.sh`, `composed_table.py` | s1–3 | `composed_v1_aggr3/` |
| Table 15 | FM calibration | `calib.py`, `r2_20261215/posthoc_metrics.py` (temperatures fitted on clean validation images) | s1–3 | `encctrl_v1_aggr/`, `r2_v1_val_s123/`, `v1_val/` |
| Table 16 | FM complementarity | `comp_rj.py`, `err_corr.py`, `per_gen.py`, `comp_stats.py` | s1–3 | `encctrl_v1_aggr/` |
| Tables 17–20 | UFD ablations (BCPR) | `run_ablation_last.sh`, `run_ablation_resume.sh` (`resume_lab_bcpr.py`), `run_ablation_retrain.sh`, `run_q_last.sh`, `run_progan_qv.sh`; evaluation `ufd_ci.py` | single runs | `ablation_ufd/` |
| Table 21 | FM, BCPR variants | `bcpr_variant_prep.py`, `run_bcpr_variants.sh` (`train_branch.py --bcpr_*`), `r2_20261215/run_sensitivity_after_pilot.sh`, `r2_20261215/variant_sensitivity.py`, seeds 2–3 of q_v = 0.005, 0.02 and σ' = [0.2, 0.05, 0.1] `r2_20261222_variants3/`; q rows `r2_20261220_qsweep/` | s1–3 | `encctrl_v1_aggr/bcprv_*.npz`, `r2_variants_s{2,3}/`, `r2_variants3_s{2,3}/`, `r2_qsweep_s{1,2,3}/` |
| Sec. 4.4: BCPR + NPR under SYM | SYM | `r2_20261215/bcpr_npr_fusion.py` | s1–3 | `r2_symmetric_baselines/` |
| Sec. 4.4: validation-weighted fusion, low-FPR operating point | FM | `r2_20261215/exp22.py`, `exp22_inference.sh`, `r2_20261215/posthoc_metrics.py` | s1–3 | `exp22_v1_mix/`, `r2_v1_val_s123/`, `encctrl_v1_aggr/`, `composed_v1_aggr3/` |
| Sec. 4.5: noise-augmentation ablation | SYM, noise probability 0 | `r2_20261215/run_review_followups.py`, `followup_reports.py` | s1–3 | `r2_noise_ablation_s{1,2,3}/` |
| Sec. 4.6: generator-disjoint check | SYM, BigGAN development split | `r2_20261215/prepare_generator_development.py`, `select_development_candidate.py`, `run_review_followups.py`; seeds 2–3 `r2_20261221_devprecheck/` (pre-registration in `PREREG.md`) | s1–3 | `r2_generator_development/` (seed 1 `dev_<config>.npz`, seeds 2–3 `dev_<config>_s{2,3}.npz`) |
| Sec. 4.6: fixed-parameter verification on six generators | SYM | `r2_20261215/run_review_followups.py`, `followup_reports.py` | s1–3 | `r2_dev_selected_s{1,2,3}/`, `r2_followup_symval/`, `r2_followup_symcomposed/` |
| Limitations: zero-shot WildRF | GenImage-trained FM and SYM models on WildRF | `r2_20261215/run_review_followups.py`, `followup_reports.py` | s1–3 | `r2_zeroshot_wild_s{1,2,3}/` |
| Response letter: coefficient step q | FM, q = 0.012 and 0.048 | `r2_20261220_qsweep/queue.sh` (`r2_20261215/train_branch_resumable.py`), `summary.py`; residual analysis `r2_20261221_mechanism/`, `r2_20261221_zerofrac/` | s1–3 | `r2_qsweep_s{1,2,3}/` |
| Response letter: NPR under original encoding with resize | original encoding, clean | `r2_20261220_npr_factorial/` | s1 | `r2_factor_raw_npr/` |

`predictions/INDEX.json` lists every prediction file with the group it belongs to.
Folder and file names are those of the original runs, so they match the names used
in the scripts (`logits/<folder>/...` in a script corresponds to `predictions/<folder>/...`).
