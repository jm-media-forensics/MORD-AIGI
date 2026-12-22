"""Count fusion recoveries, regressions, and branch bias without test-set tuning."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from posthoc_metrics import ece

CASES = [
    ('V1 aggressive', 'encctrl_v1_aggr', 'bcpr_encv1agg', 'pid_encv1agg'),
    ('Symmetric256', 'r2_symtab_aggr_s123', 'r2_symtab_bcpr_s1', 'r2_symtab_pid_s1'),
    ('Cap512', 'r2_npr_cap512_s1', 'r2_symcap512_bcpr_s1', 'r2_symcap512_pid_s1'),
    ('Fixed ROI JPEG then resize', 'r2_order_matched_seed1/jpeg_then_resize',
     'r2_order_jpeg_then_resize_bcpr_s1', 'r2_order_jpeg_then_resize_pid_s1'),
]


def condition_detail(b, p, labels):
    cb, cp, cf = (b > 0) == labels, (p > 0) == labels, (b+p > 0) == labels
    disagreement = cb != cp
    follows_p = ((b+p > 0) == (p > 0)) & disagreement
    row = {'n': len(labels), 'disagreements': int(disagreement.sum()),
           'bcpr_only_correct': int((cb & ~cp).sum()), 'pid_only_correct': int((cp & ~cb).sum()),
           'fusion_follows_pid_on_disagreement': int(follows_p.sum()),
           'recovers_bcpr_error': int((~cb & cf).sum()), 'loses_bcpr_correct': int((cb & ~cf).sum()),
           'models': {}, 'changes_by_class': {}}
    for method, correct, logits in (('BCPR', cb, b), ('PiD', cp, p)):
        probability = expit(logits.astype(np.float64))
        row['models'][method] = {
            'accuracy': float(correct.mean()*100),
            'real_accuracy': float(correct[labels == 0].mean()*100),
            'generated_accuracy': float(correct[labels == 1].mean()*100),
            'predicted_fake_rate': float((logits > 0).mean()*100),
            'ece': ece(probability, labels),
        }
    row['models']['MORD'] = {'accuracy': float(cf.mean()*100),
                            'real_accuracy': float(cf[labels == 0].mean()*100),
                            'generated_accuracy': float(cf[labels == 1].mean()*100)}
    for label, name in ((0, 'real'), (1, 'generated')):
        row['changes_by_class'][name] = {
            'recovers_bcpr_error': int((~cb & cf & (labels == label)).sum()),
            'loses_bcpr_correct': int((cb & ~cf & (labels == label)).sum()),
        }
    return row


def main():
    root = Path('logits')
    output = {'seed': 1, 'note': 'Aggregate counts across perturbations count condition-image pairs, not unique images. No fusion weights or thresholds were fitted.', 'protocols': {}}
    lines = ['# Fusion diagnosis, seed 1', '',
             '| Protocol | Conditions | BCPR | PiD | MORD | Recovered BCPR errors | Lost BCPR correct | Net correct |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for title, folder, btag, ptag in CASES:
        b = np.load(root/folder/(btag+'.npz'), allow_pickle=False)
        p = np.load(root/folder/(ptag+'.npz'), allow_pickle=False)
        for key in ('paths', 'labels', 'conditions'):
            assert np.array_equal(b[key], p[key]), (title, key)
        conditions = [str(c) for c in b['conditions']]
        labels = b['labels']
        result = {'conditions': {}}
        for condition in conditions:
            result['conditions'][condition] = condition_detail(
                b[f'logits_{condition}'][:, 0], p[f'logits_{condition}'][:, 0], labels)
        augmented = [c for c in conditions if c != 'clean']
        result['mean11_aggregate'] = condition_detail(
            np.concatenate([b[f'logits_{c}'][:, 0] for c in augmented]),
            np.concatenate([p[f'logits_{c}'][:, 0] for c in augmented]),
            np.tile(labels, len(augmented)))
        output['protocols'][title] = result
        for subset, row in (('clean', result['conditions']['clean']), ('mean11', result['mean11_aggregate'])):
            recovered, lost = row['recovers_bcpr_error'], row['loses_bcpr_correct']
            values = [row['models'][method]['accuracy'] for method in ('BCPR', 'PiD', 'MORD')]
            lines.append('| '+title+' | '+subset+' | '+' | '.join(f'{value:.2f}' for value in values)+
                         f' | {recovered} | {lost} | {recovered-lost:+d} |')
    destination = Path('results/r2_20261215/fusion_protocol_diagnosis_seed1')
    destination.with_suffix('.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    destination.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))
    for title, result in output['protocols'].items():
        for condition in ('noise_0.02', 'noise_0.05', 'blur_2.0'):
            row = result['conditions'][condition]
            print(title, condition, json.dumps(row['models']), 'recover', row['recovers_bcpr_error'],
                  'lose', row['loses_bcpr_correct'], 'disagreements', row['disagreements'],
                  'follows_pid', row['fusion_follows_pid_on_disagreement'])


if __name__ == '__main__':
    main()
