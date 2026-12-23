# WildRF Table 10: re-evaluation on the full test set (2026-12-23)

Reason: ufd_ci.py reads only .jpg/.jpeg/.png/.webp/.bmp. The WildRF Twitter test folder holds 262
.jfif files (197 real, 65 generated), so Table 10 used 2,241 of the 2,503 test images
(Twitter 421 of 683: 144 real, 277 generated). Train and val contain no .jfif files, so training
and epoch selection are unaffected.

Change: ufd_ci_full.py = ufd_ci.py with ".jfif" added to IMG_EXT. Nothing else differs.
Same checkpoints (epochs selected by validation MORD AP: s1 52, s2 81, s3 94), same preprocessing
(whole image resized to 256x256), bootstrap 500.

Checks: on the 2,241 images shared with the original run, logits must match the original npz.
The full-set numbers are reported as they come out, whatever their direction; they replace
Table 10 because they are computed on the official test set.

Addendum: the Section 4.5 WildRF Jaccard sentence (0.23-0.35) comes from the first-round joint
checkpoint ~/workspace/NPR-DeepfakeDetection-main2/checkpoints/wild/model_epoch_94.pth
(results/ufd_ci/wildrf_ep94_wildrf.npz: 0.233 / 0.236 / 0.351 on the 2,241-image subset).
It was re-evaluated with ufd_ci_full.py on all 2,503 images (results/wildrf_ep94_full_wildrf.npz).
Full-set Jaccard: 0.233 / 0.236 / 0.323 (Facebook / Reddit / Twitter); Section 4.5 now reports 0.23-0.32.
