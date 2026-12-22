import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.special import expit


root = Path('logits/r2_factor_raw')
b = np.load(root / 'r2_fact_raw_clean_bcpr_s1.npz', allow_pickle=False)
p = np.load(root / 'r2_fact_raw_clean_pid_s1.npz', allow_pickle=False)
assert np.array_equal(b['paths'], p['paths'])
y = b['labels']
bcpr = b['logits_clean'][:, 0]
pid = p['logits_clean'][:, 0]
scores = {'BCPR': bcpr, 'PiD': pid,
          'MORD_probability_average': (expit(bcpr.astype(np.float64)) + expit(pid.astype(np.float64))) / 2}
out = {'scores': {}, 'disagreement': {}, 'fusion_changes': {}}
for name, score in scores.items():
    out['scores'][name] = {
        'auc_percent': float(roc_auc_score(y, score) * 100),
        'ap_percent': float(average_precision_score(y, score) * 100),
        'real_score_median': float(np.median(score[y == 0])),
        'fake_score_median': float(np.median(score[y == 1])),
    }
disagree = (bcpr > 0) != (pid > 0)
out['disagreement'] = {
    'n': int(disagree.sum()),
    'fusion_follows_bcpr': int((((bcpr + pid > 0) == (bcpr > 0)) & disagree).sum()),
    'fusion_follows_pid': int((((bcpr + pid > 0) == (pid > 0)) & disagree).sum()),
}
correct_b = (bcpr > 0) == y
correct_f = (bcpr + pid > 0) == y
for label, name in ((0, 'real'), (1, 'fake')):
    out['fusion_changes'][name] = {
        'recovers_bcpr_errors': int(((~correct_b) & correct_f & (y == label)).sum()),
        'loses_bcpr_correct': int((correct_b & (~correct_f) & (y == label)).sum()),
    }
dest = Path('results/r2_20261215/raw_clean_seed1_diagnosis.json')
dest.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
print(json.dumps(out, indent=2))
