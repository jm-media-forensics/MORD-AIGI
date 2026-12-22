"""Summarize matched and cross-order tests with paired image uncertainty."""
import json
from pathlib import Path

import numpy as np

from factorial_summary import keys_from
from paired_comparisons import bootstrap_stratified

ARMS = ('jpeg_then_resize', 'resize_then_jpeg')
METHODS = ('BCPR', 'PiD', 'MORD', 'NPR')


def main():
    cells, reference = {}, None
    for test in ARMS:
        folder = Path('logits/r2_order_seed1')/test
        for train in ARMS:
            branches = {}
            for branch in ('bcpr', 'pid', 'npr'):
                data = np.load(folder/f'r2_order_{train}_{branch}_s1.npz', allow_pickle=False)
                keys = keys_from(data['paths'])
                if reference is None:
                    reference = {'keys': keys, 'labels': data['labels'], 'gens': data['gens'],
                                 'conditions': list(data['conditions'])}
                    assert len(keys) == 12800 and len(np.unique(data['gens'])) == 8
                if keys != reference['keys'] or not np.array_equal(data['labels'], reference['labels']):
                    raise ValueError('Test identities or labels differ between order arms')
                if not np.array_equal(data['gens'], reference['gens']) or list(data['conditions']) != reference['conditions']:
                    raise ValueError('Generator or perturbation order differs')
                branches[branch] = data
            scores = {method: [] for method in METHODS}
            for condition in reference['conditions']:
                b, p, n = [branches[branch][f'logits_{condition}'][:, 0]
                           for branch in ('bcpr', 'pid', 'npr')]
                for method, logits in zip(METHODS, (b, p, b+p, n)):
                    scores[method].append(((logits > 0) == reference['labels']).astype(float))
            cells[train, test] = {method: np.stack(values) for method, values in scores.items()}
    conditions = reference['conditions']
    assert len(conditions) == 12 and conditions[0] == 'clean'
    rng = np.random.default_rng(20261217)

    def describe(values):
        interval = bootstrap_stratified(values, reference['labels'], reference['gens'], 5000, rng)
        return {'mean_percent': float(values.mean()*100),
                'ci95_image_percent': [float(value*100) for value in interval]}

    output = {'seed': 1, 'conditions': conditions,
              'note': 'Image uncertainty conditional on this training seed. Cross-order tests isolate test-processing sensitivity for each frozen model.',
              'cells': {}, 'matched_order_effect': {}}
    lines = ['# Fixed-region JPEG/resize order: seed 1', '',
             'Same source region and JPEG settings for each image pair. Lossless PNG caches.',
             'A: JPEG then resize. B: resize then JPEG. All outputs 256x256.', '',
             '| Train order | Test order | Model | Clean (%) | Mean 11 (%) |',
             '|---|---|---|---:|---:|']
    for (train, test), scores in cells.items():
        output['cells'][f'{train}/{test}'] = {}
        for method, values in scores.items():
            row = {'clean': describe(values[0]), 'mean11': describe(values[1:].mean(axis=0)),
                   'per_condition': dict(zip(conditions, (values.mean(axis=1)*100).tolist()))}
            output['cells'][f'{train}/{test}'][method] = row
            lines.append(f"| {train} | {test} | {method} | {row['clean']['mean_percent']:.2f} | {row['mean11']['mean_percent']:.2f} |")
    lines += ['', '| Model | Matched B minus matched A clean (pp) | Mean 11 difference (pp) |',
              '|---|---:|---:|']
    for method in METHODS:
        difference = cells[ARMS[1], ARMS[1]][method]-cells[ARMS[0], ARMS[0]][method]
        row = {'clean': describe(difference[0]), 'mean11': describe(difference[1:].mean(axis=0))}
        output['matched_order_effect'][method] = row
        lines.append(f"| {method} | {row['clean']['mean_percent']:+.2f} | {row['mean11']['mean_percent']:+.2f} |")
    destination = Path('results/r2_20261215/order_control_seed1')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix('.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    destination.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
