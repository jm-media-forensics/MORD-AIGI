# EXP-27: seeds 2 and 3 for the three single-run FM BCPR variants (written 2026-12-22, before any training)

Purpose: Table 21 reports every BCPR variant as mean +- SD over seeds 1-3. Three variants have only
seed 1 (q_v=0.005, q_v=0.02, sigma_p=[0.2,0.05,0.1]). This run completes them; it is a replication of
already reported settings, not a new search, and is not used to select any configuration.

Protocol (identical to run_bcpr_variants.sh and r2_20261215/run_sensitivity_after_pilot.sh):
- data /mnt/data/reviewcode_data/encctrl/v1 (FM), aggressive augmentation, niter 50, batch 64, lr 4e-4,
  cropSize 224, train_branch.py, BCPR branch only, seeds 2 and 3.
- flags: qv0005 --bcpr_qv 0.005 ; qv002 --bcpr_qv 0.02 ; sp_fine3 --bcpr_sigma_p 0.2 0.05 0.1
- evaluation: dump_logits.py --cap 800 on the FM test pool, one call per seed with the three variants
  (same as the other seed-2/3 variants), output logits/r2_variants3_s{2,3}.
- fusion in the table: each variant with the PiD branch of the same seed (logits/encctrl_v1_aggr).
- reporting: mean +- SD over seeds 1-3 and the sign of the seed-paired difference from the default,
  whatever the outcome. No reruns, no checkpoint selection (model_last).
Known limitation: Gaussian noise is redrawn per dump_logits call (no joint re-evaluation, by decision
of the author on 2026-12-22); the same holds for the existing seed-2/3 variants.
