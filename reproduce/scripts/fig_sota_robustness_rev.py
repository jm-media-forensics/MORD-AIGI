# -*- coding: utf-8 -*-
"""
Revised Fig. 6 (sota_robustness_2row.pdf): same plot as paper/fig_sota_robustness.py, with the
cross-generator NPR and UnivFD rows replaced by the same-pool evaluation in
results/baseline_ckpt_check.json (every image perturbed once and fed to all detectors).

  * UnivFD (fc_best): identical to the submitted values except resize_0.7, which was
    mistyped as 76.90 (evaluated 75.91).
  * NPR: the submitted row (mean 71.59) came from a separate evaluation; the same-pool
    values give mean 72.35.

The MORD rows and the in-distribution row are unchanged.

  python fig_sota_robustness_rev.py --out results/figs/sota_robustness_2row_rev.pdf
"""
import importlib.util
import os
import sys

PAPER = "/mnt/data/recert/mord_repro/paper/fig_sota_robustness.py"
spec = importlib.util.spec_from_file_location("fig_sota", PAPER)
fig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fig)

fig.CROSSGEN["NPR"] = dict(jpeg=[75.30, 72.99, 71.73], blur=[80.02, 84.26, 73.13],
                           noise=[68.61, 58.92, 52.45], resize=[80.22, 78.24])
fig.CROSSGEN["UnivFD"]["resize"] = [74.15, 75.91]

if __name__ == "__main__":
    if "--out" not in sys.argv:
        sys.argv += ["--out", "results/figs/sota_robustness_2row_rev.pdf"]
    os.makedirs("results/figs", exist_ok=True)
    fig.main()
