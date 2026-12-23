# Pre-check before extending the generator-disjoint development check to three seeds

Written 2026-12-21 before any seed-2/3 development logits were computed.

Context: the seed-1 development check (EXP-12) compared seven BCPR configurations on the
BigGAN development set (600 real + 600 generated, SYM), each fused with PiD seed 1, by clean
MORD AUROC. Default 72.16%, best alternative k2 69.41%. Only seed 1 exists for alternatives.

Pre-check (inference only, no training):
- Evaluate default BCPR seeds 1, 2, 3 (checkpoints/r2_symtab_aggr_bcpr_s{1,2,3}) with PiD of the
  same seed (checkpoints/r2_symtab_aggr_pid_s{1,2,3}) on the development set, clean only, with
  the same command as the original step (eval_symmetric_baselines.py, cap 0, batch 16).
- MORD score = mean of the two sigmoid probabilities; criterion = roc_auc_score (as in
  select_development_candidate.py).

Validity gate: seed 1 must reproduce 72.16% (|diff| < 0.01 pp); otherwise stop and investigate.

Decision rule (fixed now):
- If the three-seed mean default MORD AUROC > 69.41%, train the six alternatives with seeds 2 and 3
  (each fused with PiD of the same seed) and rank by three-seed mean MORD AUROC; report the result
  whatever it is.
- Otherwise stop and keep the current single-seed wording.

Label: retrospective (decided after seeing the seed-1 results); does not create new independent evidence.
