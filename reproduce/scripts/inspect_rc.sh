#!/bin/bash
cd ~/reviewcode || exit 1
echo "== ufd_ci dir"; ls results/ufd_ci results/wildrf_independent results/progan_independent results/genimage_clean_independent
echo "== savez context"; sed -n 140,200p ufd_ci.py
~/anaconda3/envs/npr/bin/python - <<'EOF'
import numpy as np, glob
for f in ["results/progan_independent/independent_s1_ufd.npz", "results/epoch_scan/eplast_ufd.npz"] + sorted(glob.glob("results/ufd_ci/*.npz"))[:3]:
    try:
        d = np.load(f, allow_pickle=True); print(f, {k: d[k].shape for k in d.files})
    except Exception as e: print(f, e)
EOF
echo "== dump_logits head"; sed -n 1,40p dump_logits.py
echo "== wildrf_mean_ci head"; sed -n 1,50p wildrf_mean_ci.py
