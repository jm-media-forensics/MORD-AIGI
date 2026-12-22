"""Collect complete seed-1 test outputs with protocol and source provenance."""
import json
from pathlib import Path

import numpy as np

from factorial_summary import aligned_logits, keys_from
from paired_comparisons import load

ROOT = Path('/home/ubuntu/reviewcode')
CONDITIONS = ['clean', 'jpeg_95', 'jpeg_85', 'jpeg_75', 'blur_0.5', 'blur_1.0',
              'blur_2.0', 'noise_0.01', 'noise_0.02', 'noise_0.05', 'resize_0.5', 'resize_0.7']
CASES = [
    ('Raw, no degradation augmentation', 'r2_raw_seed1_robustness',
     'r2_fact_raw_clean_bcpr_s1', 'r2_fact_raw_clean_pid_s1', None),
    ('Raw, aggressive augmentation', 'r2_raw_seed1_robustness',
     'r2_fact_raw_aggr_bcpr_s1', 'r2_fact_raw_aggr_pid_s1', None),
    ('V1 JPEG-matched, aggressive augmentation', 'encctrl_v1_aggr',
     'bcpr_encv1agg', 'pid_encv1agg', 'npr_encv1agg'),
    ('Symmetric stretch256 then JPEG', 'r2_symtab_aggr_s123',
     'r2_symtab_bcpr_s1', 'r2_symtab_pid_s1', None),
    ('Cap512, crop256, then JPEG', 'r2_npr_cap512_s1',
     'r2_symcap512_bcpr_s1', 'r2_symcap512_pid_s1', 'r2_symcap512_npr_s1'),
    ('Fixed ROI, JPEG then resize', 'r2_order_matched_seed1/jpeg_then_resize',
     'r2_order_jpeg_then_resize_bcpr_s1', 'r2_order_jpeg_then_resize_pid_s1',
     'r2_order_jpeg_then_resize_npr_s1'),
]


def main():
    first = load(ROOT/'logits'/CASES[0][1]/(CASES[0][2]+'.npz'))
    keys, labels = keys_from(first['paths']), first['labels']
    assert len(keys) == 12800
    output = {'seed': 1, 'n_images': len(keys), 'conditions': CONDITIONS,
              'mean_definition': 'Arithmetic mean of 11 perturbed accuracies, excluding clean',
              'note': 'Same source identities across protocols; regions and processing differ. Shared noise within joint evaluation runs. Do not treat cross-protocol differences as pure order effects.',
              'protocols': {}}
    for title, folder, bt, pt, nt in CASES:
        paths = {'BCPR': ROOT/'logits'/folder/(bt+'.npz'),
                 'PiD': ROOT/'logits'/folder/(pt+'.npz')}
        if nt:
            paths['NPR'] = ROOT/'logits'/folder/(nt+'.npz')
        elif title == 'Symmetric stretch256 then JPEG':
            paths['NPR'] = ROOT/'logits/r2_symmetric_baselines/r2_symtab_npr_s1.npz'
        row = {'source_files': {name: str(path) for name, path in paths.items()}, 'models': {}}
        aligned = {}
        for name, path in paths.items():
            data = load(path)
            if list(data['conditions']) != CONDITIONS:
                raise ValueError(f'Incomplete conditions in {path}')
            source_keys = keys_from(data['paths'])
            if set(source_keys) != set(keys):
                raise ValueError(f'Different source identities in {path}')
            where = {key: index for index, key in enumerate(source_keys)}
            order = np.array([where[key] for key in keys])
            if not np.array_equal(data['labels'][order], labels):
                raise ValueError(f'Different labels in {path}')
            aligned[name] = {condition: data[f'logits_{condition}'][order, 0] for condition in CONDITIONS}
        aligned['MORD'] = {condition: aligned['BCPR'][condition]+aligned['PiD'][condition]
                           for condition in CONDITIONS}
        for method, scores in aligned.items():
            accuracy = {condition: float(((score > 0) == labels).mean()*100)
                        for condition, score in scores.items()}
            accuracy['mean_11'] = float(np.mean([accuracy[c] for c in CONDITIONS[1:]]))
            row['models'][method] = accuracy
        output['protocols'][title] = row

    lines = ['# Current complete processing-control results', '',
             'All detailed tables below use seed 1 and 12,800 source image identities.',
             'Mean 11 excludes clean. Protocols differ in input regions and processing.',
             'Validation accuracies are excluded. Fixed-ROI resize-then-JPEG and cross-order tests remain pending.', '',
             '| Condition | '+' | '.join(output['protocols'])+' |',
             '|---|'+'---:|'*len(output['protocols'])]
    for condition in CONDITIONS+['mean_11']:
        values = [row['models']['MORD'][condition] for row in output['protocols'].values()]
        lines.append('| '+condition+' | '+' | '.join(f'{value:.2f}' for value in values)+' |')
    lines += ['', '## Branch and baseline summary', '',
              '| Protocol | Model | Clean (%) | Mean 11 (%) |', '|---|---|---:|---:|']
    for protocol, row in output['protocols'].items():
        for method in ('BCPR', 'PiD', 'MORD', 'NPR'):
            if method in row['models']:
                values = row['models'][method]
                lines.append(f"| {protocol} | {method} | {values['clean']:.2f} | {values['mean_11']:.2f} |")
    for protocol, row in output['protocols'].items():
        methods = [method for method in ('BCPR', 'PiD', 'MORD', 'NPR') if method in row['models']]
        lines += ['', '## '+protocol, '', '| Condition | '+' | '.join(methods)+' |',
                  '|---|'+'---:|'*len(methods)]
        for condition in CONDITIONS+['mean_11']:
            lines.append('| '+condition+' | '+' | '.join(f"{row['models'][method][condition]:.2f}" for method in methods)+' |')
    factorial = json.loads((ROOT/'results/r2_20261215/factorial_summary_cloud.json').read_text())
    symmetric = json.loads((ROOT/'results/r2_20261215/symmetric_matched_summary.json').read_text())
    output['three_seed_factorial'] = factorial
    output['three_seed_symmetric'] = symmetric
    lines += ['', '## Three-seed clean factorial (common cloud evaluation backend)', '',
              '| Protocol | MORD clean mean (%) | Seed SD (pp) |', '|---|---:|---:|']
    for arm, values in factorial['arms'].items():
        lines.append(f"| {arm} | {values['mean_pp']:.2f} | {values['seed_sd_pp']:.2f} |")
    lines += ['', '## Three-seed stretch256 symmetric control', '',
              (ROOT/'results/r2_20261215/symmetric_matched_summary.md').read_text()]
    destination = ROOT/'results/r2_20261215/current_complete_results'
    destination.with_suffix('.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    destination.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines[:20]))


if __name__ == '__main__':
    main()
