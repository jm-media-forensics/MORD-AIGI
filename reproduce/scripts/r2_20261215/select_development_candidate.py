"""Select only from frozen BigGAN development logits, without opening test files."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from followup_spec import CANDIDATES, candidate_checkpoint, save_json


def main():
    out = Path('results/r2_20261215/development_selection.json')
    if out.exists():
        print('Selection already frozen; retaining it')
        return
    folder = Path('logits/r2_generator_development')
    p = np.load(folder/'dev_pid.npz', allow_pickle=False)
    rows = []
    for name, flags in CANDIDATES:
        b = np.load(folder/f'dev_{name}.npz', allow_pickle=False)
        for key in ('paths', 'labels'):
            assert np.array_equal(b[key], p[key])
        assert set(b['gen_names']) == {'biggan'}
        score = (expit(b['logits_clean'].ravel().astype(float))+
                 expit(p['logits_clean'].ravel().astype(float)))/2
        rows.append({'candidate': name, 'flags': flags,
                     'development_mord_auroc': float(roc_auc_score(b['labels'], score)),
                     'development_mord_accuracy': float(((score > .5) == b['labels']).mean()),
                     'seed1_checkpoint': candidate_checkpoint(name)})
    chosen = max(rows, key=lambda r: r['development_mord_auroc'])
    save_json(out, {'chosen': chosen, 'candidates': rows,
                   'criterion': 'Highest clean development MORD AUROC; first declared candidate breaks exact ties',
                   'limitation': 'Retrospective generator-disjoint verification, not new independent benchmark evidence.'})
    print(json.dumps(chosen, indent=2))


if __name__ == '__main__':
    main()
