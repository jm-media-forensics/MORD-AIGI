"""Summarize paired raw-format seed-1 robustness with and without augmentation."""
import json
from pathlib import Path

import numpy as np


def main():
    folder = Path('logits/r2_raw_seed1_robustness')
    results = {}
    reference = None
    conditions = ['clean', 'jpeg_95', 'jpeg_85', 'jpeg_75', 'blur_0.5',
                  'blur_1.0', 'blur_2.0', 'noise_0.01', 'noise_0.02',
                  'noise_0.05', 'resize_0.5', 'resize_0.7']
    for arm in ('raw_clean', 'raw_aggr'):
        branches = {}
        for branch in ('bcpr', 'pid'):
            data = np.load(folder / f'r2_fact_{arm}_{branch}_s1.npz', allow_pickle=False)
            if reference is None:
                reference = {key: data[key] for key in ('labels', 'paths', 'gens', 'conditions')}
            if any(not np.array_equal(reference[key], data[key]) for key in reference):
                raise ValueError('Evaluation identities, labels, or conditions differ')
            if list(data['conditions']) != conditions:
                raise ValueError('Unexpected perturbation list')
            branches[branch] = data
        results[arm] = {}
        for condition in conditions:
            b = branches['bcpr'][f'logits_{condition}'][:, 0]
            p = branches['pid'][f'logits_{condition}'][:, 0]
            scores = {'BCPR': b, 'PiD': p, 'MORD': b+p}
            results[arm][condition] = {
                name: float(((score > 0) == reference['labels']).mean()*100)
                for name, score in scores.items()}
        results[arm]['mean_11'] = {
            name: float(np.mean([results[arm][condition][name] for condition in conditions[1:]]))
            for name in ('BCPR', 'PiD', 'MORD')}
    lines = ['# Raw-format seed 1 robustness', '',
             'Identical 12,800 image identities and shared perturbations for all four branch models.',
             'Random seed 20261216. Mean 11 excludes clean. Single training seed.', '',
             '| Condition | No aug BCPR | No aug PiD | No aug MORD | Agg BCPR | Agg PiD | Agg MORD | MORD difference (pp) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for condition in conditions+['mean_11']:
        old, new = results['raw_clean'][condition], results['raw_aggr'][condition]
        values = [old[name] for name in ('BCPR', 'PiD', 'MORD')]
        values += [new[name] for name in ('BCPR', 'PiD', 'MORD')]
        lines.append('| '+condition+' | '+' | '.join(f'{value:.2f}' for value in values)+
                     f" | {new['MORD']-old['MORD']:+.2f} |")
    destination = Path('results/r2_20261215/raw_seed1_robustness')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix('.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
    destination.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
