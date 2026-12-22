"""Frozen R2 follow-up choices, declared before reading their new outcomes."""
from pathlib import Path

SYM = '/mnt/data/reviewcode_data/r2_sym256_qtable'
V1 = '/mnt/data/reviewcode_data/encctrl/v1'
DEVELOPMENT = '/mnt/data/reviewcode_data/r2_generator_development'
CANDIDATES = [
    ('default', []),
    ('k2', ['--bcpr_block', '2']),
    ('k8', ['--bcpr_block', '8']),
    ('q012', ['--bcpr_q', '0.012']),
    ('q048', ['--bcpr_q', '0.048']),
    ('qv005', ['--bcpr_qv', '0.005']),
    ('qv05', ['--bcpr_qv', '0.05']),
]
COMPOSED = 'resize_0.5+jpeg_75,blur_1.0+jpeg_75,noise_0.02+jpeg_75'


def default_checkpoint(branch, seed):
    return f'checkpoints/r2_symtab_aggr_{branch}_s{seed}/model_last.pth'


def candidate_name(candidate):
    return f'r2_dev_{candidate}_bcpr_s1'


def candidate_checkpoint(candidate):
    return (default_checkpoint('bcpr', 1) if candidate == 'default' else
            f'checkpoints/{candidate_name(candidate)}/model_last.pth')


def save_json(path, obj):
    import json
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(temporary, path)
