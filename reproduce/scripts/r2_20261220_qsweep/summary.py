"""EXP-25 summary: q-variant minus default BCPR, seed-paired, same-run eval (identical noise)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'r2_20261215')
from paired_comparisons import bootstrap_stratified, conditions_from, correct, load

ref = load(Path('logits/r2_qsweep_s1/default_s1.npz'))
paths, labels, gens = ref['paths'], ref['labels'], ref['gens']
conds = conditions_from(ref)
subsets = {'clean': ['clean'], 'noise': [c for c in conds if c.startswith('noise_')],
           'mean_11': [c for c in conds if c != 'clean']}
raw, absacc = {}, {}
for s in (1, 2, 3):
    d = Path(f'logits/r2_qsweep_s{s}')
    pid = load(d / f'pid_s{s}.npz', paths)
    for name in ('default', 'q012', 'q048'):
        ds = load(d / f'{name}_s{s}.npz', paths)
        assert conditions_from(ds) == conds
        raw[(s, name)] = {}
        for sub, sel in subsets.items():
            b = np.stack([correct(ds[f'logits_{c}'][:, 0], labels) for c in sel]).mean(0)
            f = np.stack([correct(ds[f'logits_{c}'][:, 0] + pid[f'logits_{c}'][:, 0], labels) for c in sel]).mean(0)
            raw[(s, name)][sub] = {'BCPR': b, 'MORD': f}
            absacc[f'{name}:s{s}:{sub}:BCPR'] = float(b.mean() * 100)
            absacc[f'{name}:s{s}:{sub}:MORD'] = float(f.mean() * 100)
rng = np.random.default_rng(20261215)
out = {'n_images': int(len(labels)), 'conditions': conds, 'absolute': absacc, 'comparisons': {}}
md = ['# EXP-25 coefficient step q, FM, three seeds, paired to default', '',
      '| Variant | Subset | Model | Diff (pp) | 95% image CI | Per seed | Seed SD |', '|---|---|---|---:|---:|---:|---:|']
for v in ('q012', 'q048'):
    for sub in subsets:
        for m in ('BCPR', 'MORD'):
            diff = np.stack([raw[(s, v)][sub][m] - raw[(s, 'default')][sub][m] for s in (1, 2, 3)])
            ps = diff.mean(1) * 100; pi = diff.mean(0)
            pt = float(pi.mean() * 100)
            ci = [float(x * 100) for x in bootstrap_stratified(pi, labels, gens, 5000, rng)]
            sd = float(ps.std(ddof=1))
            out['comparisons'][f'{v}:{sub}:{m}'] = {'difference_pp': pt, 'ci95_image_pp': ci, 'per_seed_pp': ps.tolist(), 'seed_sd_pp': sd}
            md.append(f'| {v} | {sub} | {m} | {pt:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | ' + ', '.join(f'{x:+.2f}' for x in ps) + f' | {sd:.3f} |')
dst = Path('r2_20261220_qsweep/qsweep_summary')
dst.with_suffix('.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
dst.with_suffix('.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print('\n'.join(md))
