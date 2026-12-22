"""Early fixed-ROI order comparison using the completed BCPR/PiD weights."""
import json
from pathlib import Path

import numpy as np

from factorial_summary import aligned_logits, keys_from
from paired_comparisons import load


def main():
    root = Path('logits/r2_order_early_clean_seed1')
    arms = ('jpeg_then_resize', 'resize_then_jpeg')
    first = load(root/arms[0]/f'r2_order_{arms[0]}_bcpr_s1.npz')
    keys, labels = keys_from(first['paths']), first['labels']
    if len(keys) != 12800:
        raise ValueError('Unexpected early test pool')
    output = {'seed': 1, 'n_images': len(keys), 'condition': 'clean', 'cells': {}}
    lines = ['# Fixed-region processing order: early seed-1 clean test', '',
             '| Training order | Test order | BCPR (%) | PiD (%) | MORD (%) |',
             '|---|---|---:|---:|---:|']
    for train in arms:
        for test in arms:
            b = aligned_logits(root/test/f'r2_order_{train}_bcpr_s1.npz', keys, labels)
            p = aligned_logits(root/test/f'r2_order_{train}_pid_s1.npz', keys, labels)
            row = {name: float(((score > 0) == labels).mean()*100)
                   for name, score in (('BCPR', b), ('PiD', p), ('MORD', b+p))}
            output['cells'][f'{train}/{test}'] = row
            lines.append(f"| {train} | {test} | {row['BCPR']:.2f} | {row['PiD']:.2f} | {row['MORD']:.2f} |")
    destination = Path('results/r2_20261215/order_early_clean_seed1')
    destination.with_suffix('.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    destination.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
