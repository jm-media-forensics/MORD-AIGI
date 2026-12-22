"""Compare completed raw-format seed-1 models on identical clean test images."""
import json
from pathlib import Path

import numpy as np


def main():
    folder = Path('logits/r2_factor_raw')
    output = {}
    reference = None
    lines = ['# Raw-format seed 1: clean test results', '',
             '12,800 identical test images, 8 generators, 6,400 real and 6,400 generated.', '',
             '| Training | Model | Accuracy (%) | Real accuracy (%) | Generated accuracy (%) |',
             '|---|---|---:|---:|---:|']
    for arm in ('raw_clean', 'raw_aggr'):
        branches = {}
        for branch in ('bcpr', 'pid'):
            data = np.load(folder / f'r2_fact_{arm}_{branch}_s1.npz', allow_pickle=False)
            if reference is None:
                reference = {key: data[key] for key in ('paths', 'labels', 'gens', 'gen_names')}
            for key, value in reference.items():
                if not np.array_equal(value, data[key]):
                    raise ValueError(f'Image/label alignment failed for {arm}/{branch}/{key}')
            branches[branch] = data['logits_clean'][:, 0]
        labels = reference['labels']
        if len(labels) != 12800 or len(reference['gen_names']) != 8:
            raise ValueError('Unexpected test pool')
        scores = {'BCPR': branches['bcpr'], 'PiD': branches['pid'],
                  'MORD': branches['bcpr'] + branches['pid']}
        result = {'overall': {}, 'per_generator': {}}
        for name, score in scores.items():
            correct = (score > 0) == labels
            metrics = {'accuracy': float(correct.mean()*100),
                       'real_accuracy': float(correct[labels == 0].mean()*100),
                       'generated_accuracy': float(correct[labels == 1].mean()*100)}
            result['overall'][name] = metrics
            lines.append(f"| {arm} | {name} | {metrics['accuracy']:.2f} | "
                         f"{metrics['real_accuracy']:.2f} | {metrics['generated_accuracy']:.2f} |")
            for index, generator in enumerate(reference['gen_names']):
                group = reference['gens'] == index
                result['per_generator'].setdefault(str(generator), {})[name] = float(correct[group].mean()*100)
        output[arm] = result
    lines += ['', '| Generator | No augmentation MORD (%) | Aggressive augmentation MORD (%) | Difference (pp) |',
              '|---|---:|---:|---:|']
    for generator, values in output['raw_clean']['per_generator'].items():
        old = values['MORD']
        new = output['raw_aggr']['per_generator'][generator]['MORD']
        lines.append(f'| {generator} | {old:.2f} | {new:.2f} | {new-old:+.2f} |')
    destination = Path('results/r2_20261215/raw_seed1_augmentation_comparison')
    destination.with_suffix('.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    destination.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
