"""EXP-23: change only resize/crop policy of the raw-clean seed-3 recipe.

Run on lab server 29, in the existing npr environment. Original checkpoints,
source datasets, and baseline predictions remain read-only. No early stopping
or test-based model selection. Both new branches are trained independently.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

REPO = Path('/home/ubuntu/reviewcode')
EXP = REPO / 'r2_20261219_native_s23/raw_s3'
DATA = Path('/home/ubuntu/workspace/NPR-DeepfakeDetection-main2/datasets/dataset_out')
VAL = Path('/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/val/stable_diffusion_v_1_4')
TEST = Path('/mnt/data/genimage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/test')
CKPTS = REPO / 'checkpoints'
OLD = {b: 'r2_fact_raw_clean_%s_s3' % b for b in ['bcpr', 'pid']}
NEW = {b: 'r2_raw_native_clean_%s_s3' % b for b in ['bcpr', 'pid']}
PY = sys.executable


def timestamp():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def status(stage, **fields):
    value = dict(stage=stage, updated_at=timestamp(), runner_pid=os.getpid(), **fields)
    write_json(EXP / 'status.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def old_name(branch):
    return CKPTS / OLD[branch] / 'model_last.pth'


def run_logged(command, logfile, stage):
    print('COMMAND', json.dumps(command), flush=True)
    with logfile.open('a', encoding='utf-8') as stream:
        proc = subprocess.Popen(command, cwd=str(REPO), stdout=stream, stderr=subprocess.STDOUT,
                                env=dict(os.environ, MORD_REPO='/home/ubuntu/MORD-AIGI'))
        status(stage, child_pid=proc.pid, log=str(logfile), command=command)
        code = proc.wait()
    if code:
        raise RuntimeError('%s exited with code %s; see %s' % (stage, code, logfile))


def preflight():
    assert torch.cuda.is_available(), 'CUDA unavailable'
    assert shutil.disk_usage(str(REPO)).free > 2 * 1024**3, 'Less than 2 GiB free'
    configs = {}
    for branch in ['bcpr', 'pid']:
        ck = torch.load(old_name(branch), map_location='cpu', weights_only=False)
        opt = ck['args']
        expected = dict(batch_size=64, lr=0.0004, niter=50, cropSize=224,
                        loadSize=256, aug_weight=0.0, aug_preset='aggressive',
                        beta1=0.9, delr_freq=10, last_epoch=-1, num_threads=8)
        for key, value in expected.items():
            assert opt[key] == value, (branch, key, opt[key], value)
        assert ck['seed']==3; assert ck['epoch'] == 49 and ck['bcpr_cfg'] is None
        configs[branch] = opt
    counts = {}
    for split, path, expected in [('train', DATA / 'train/stable_diffusion_v_1_4', 5400),
                                  ('val', VAL, 600)]:
        counts[split] = {}
        for cls in ['0_real', '1_fake']:
            files = sorted(p for p in (path / cls).iterdir() if p.is_file())
            assert len(files) == expected, (split, cls, len(files))
            counts[split][cls] = len(files)
    hashes = {}
    snapshot = EXP / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for base, rel in [(REPO, 'r2_20261215/train_branch_resumable.py'),
                      (REPO, 'dump_logits.py'), (REPO, 'branch_model.py'),
                      (Path('/home/ubuntu/MORD-AIGI'), 'data/datasets_paired.py'),
                      (Path('/home/ubuntu/MORD-AIGI'), 'data/robust_augment.py'),
                      (Path('/home/ubuntu/MORD-AIGI'), 'train_robust_paired.py'),
                      (Path('/home/ubuntu/MORD-AIGI'), 'networks/resnet.py')]:
        p = base / rel
        hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        dest = snapshot / (base.name + '__' + rel.replace('/', '__'))
        shutil.copy2(p, dest)
    for branch in ['bcpr', 'pid']:
        p = old_name(branch)
        hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    for branch in ['bcpr', 'pid']:
        path = REPO / ('logits/r2_factor_raw/%s.npz' % OLD[branch])
        with np.load(path, allow_pickle=False) as data:
            assert len(data['labels']) == 12800
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(EXP / 'protocol.json', dict(
        experiment='EXP-23', created_at=timestamp(), seed=3, baseline_args=configs,
        train_counts=counts, only_intended_treatment='remove Resize(256,256), retain native tile+crop',
        train='RGB decode; tile if smaller than 224; random crop 224; horizontal flip',
        eval='RGB decode; tile if smaller than 256; center crop 256; no extra degradation',
        optimization='Adam lr=0.0004 beta=(0.9,0.999), no weight decay; clip norm=1; lr *=0.9 every 10 epochs',
        augmentation='aug_weight=0; augmented forward is skipped; loader and RNG calls retained',
        epoch_indices=[-1,49], actual_passes=51, nominal_niter=50,
        checkpoint_selection='final epoch 49, no selection by validation or test',
        test_pool='same 12800 identities, 800 real + 800 fake per generator, 8 generators',
        comparison_note='Old training was on rented3090; new training is on lab4070SUPER. Same seed does not guarantee identical GPU floating-point results.',
        gpu=torch.cuda.get_device_name(0), python=sys.version, torch=torch.__version__,
        baseline_checkpoints={b:str(old_name(b)) for b in OLD},
        new_checkpoints={b:str(CKPTS / NEW[b] / 'model_last.pth') for b in NEW},
        unchanged_inputs_sha256=hashes))


def summarize():
    results = {}
    for policy in ['resize', 'native']:
        folder = EXP / ('logits_' + policy)
        for training, names in [('resize', OLD), ('native', NEW)]:
            with np.load(folder / (names['bcpr'] + '.npz'), allow_pickle=False) as b, \
                 np.load(folder / (names['pid'] + '.npz'), allow_pickle=False) as p:
                for key in ['paths', 'labels', 'gens']:
                    assert np.array_equal(b[key], p[key]), key
                y, gens = b['labels'], b['gens']
                assert len(y) == 12800
                for cls in [0, 1]:
                    for gen in np.unique(gens):
                        assert np.sum((y == cls) & (gens == gen)) == 800
                scores = {}
                for method, z in [('BCPR', b['logits_clean'][:,0]),
                                  ('PiD', p['logits_clean'][:,0]),
                                  ('MORD', b['logits_clean'][:,0] + p['logits_clean'][:,0])]:
                    ok = (z > 0) == y
                    scores[method] = dict(accuracy=float(ok.mean()*100),
                        real_accuracy=float(ok[y==0].mean()*100),
                        fake_accuracy=float(ok[y==1].mean()*100),
                        per_generator={str(name):float(ok[gens==i].mean()*100)
                                       for i,name in enumerate(b['gen_names'])})
                results[training + '_train__' + policy + '_test'] = scores
    # Check baseline reproduction against the retained original lab inference.
    baseline_check = {}
    for branch, method in [('bcpr','BCPR'), ('pid','PiD')]:
        with np.load(REPO / ('logits/r2_factor_raw/%s.npz' % OLD[branch]), allow_pickle=False) as old, \
             np.load(EXP / 'logits_resize' / (OLD[branch]+'.npz'), allow_pickle=False) as new:
            for key in ['paths','labels','gens']:
                assert np.array_equal(old[key],new[key]), ('baseline pool mismatch',key)
            baseline_check[method] = dict(
                old_accuracy=float(((old['logits_clean'][:,0]>0)==old['labels']).mean()*100),
                reevaluated_accuracy=float(((new['logits_clean'][:,0]>0)==new['labels']).mean()*100),
                max_abs_logit_difference=float(np.max(np.abs(old['logits_clean']-new['logits_clean']))))
    protocol=json.loads((EXP/'protocol.json').read_text())
    for path, digest in protocol['unchanged_inputs_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest, path
    # Compare saved trainer options to the old run, allowing only new output/data paths.
    for branch in ['bcpr','pid']:
        ck=torch.load(CKPTS/NEW[branch]/'model_last.pth',map_location='cpu',weights_only=False)
        original=protocol['baseline_args'][branch]
        differences={k:[original.get(k),v] for k,v in ck['args'].items()
                     if original.get(k)!=v and k not in ['name','dataroot','checkpoints_dir']}
        assert not differences, differences
        assert ck['seed']==3; assert ck['epoch']==49 and ck['bcpr_cfg'] is None
        state=torch.load(CKPTS/NEW[branch]/'train_state_last.pth',map_location='cpu',weights_only=False)
        assert state['config']['no_resize'] is True
    report=dict(experiment='EXP-23', seed=3, completed_at=timestamp(), results=results,
                baseline_reproduction=baseline_check, original_inputs_unchanged=True,
                note='Single seed; train/test crop changes include both resampling and spatial field of view. Does not alone establish generator-trace versus compression-trace causality.')
    write_json(EXP/'summary.json',report)
    lines=['# EXP-23 原始格式：仅改变缩放/裁剪，seed 3','',
        '所有结果为相同12,800张图上的干净准确率（%），优化参数和轮数固定。','',
        '| 训练预处理 | 测试预处理 | BCPR | PiD | MORD |','|---|---|---:|---:|---:|']
    for train in ['resize','native']:
        for test in ['resize','native']:
            row=results[train+'_train__'+test+'_test']
            labels={'resize':'缩放256','native':'原分辨率裁剪'}
            lines.append('| %s | %s | %.4f | %.4f | %.4f |' %
                         (labels[train], labels[test],row['BCPR']['accuracy'],row['PiD']['accuracy'],row['MORD']['accuracy']))
    lines += ['', '仅seed 3；同一训练图像和超参数，原训练在3090，新训练在4070 SUPER；保留硬件数值差异的限制。',
              '取消整图缩放并改为局部裁剪，同时改变了插值与取景范围，不能将差异全部归因于插值或生成痕迹。']
    (EXP/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    os.chdir(str(REPO)); EXP.mkdir(exist_ok=True)
    lock=(EXP/'runner.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (EXP/'done.json').exists():
        print('Already completed',flush=True); return
    try:
        status('preflight'); preflight()
        # Independent training, one branch at a time; no existing process is stopped.
        for branch in ['pid','bcpr']:
            name=NEW[branch]
            if (CKPTS/name/'done.json').exists():
                continue
            command=[PY,str(REPO/'r2_20261215/cloud3090_train_entry.py'),
                '--branch',branch,'--seed','3','--name',name,
                '--dataroot',str(DATA),'--val_dir',str(VAL),
                '--classes','stable_diffusion_v_1_4','--batch_size','64',
                '--lr','0.0004','--niter','50','--cropSize','224',
                '--aug_preset','aggressive','--aug_weight','0','--num_threads','8',
                '--save_every','0','--no_resize']
            run_logged(command,EXP/('train_'+branch+'.log'),'training_'+branch)
        models=[]
        for names in [OLD,NEW]:
            for branch in ['bcpr','pid']:
                name=names[branch]
                models += ['--model','%s:%s:%s'%(branch,name,CKPTS/name/'model_last.pth')]
        for policy in ['resize','native']:
            command=[PY,str(REPO/'dump_logits.py'),'--test_root',str(TEST),
                '--cap','800','--conditions','clean','--out_dir',str(EXP/('logits_'+policy))]+models
            if policy=='native': command+=['--no_resize']
            run_logged(command,EXP/('eval_'+policy+'.log'),'evaluating_'+policy)
        status('summarizing'); summarize()
        write_json(EXP/'done.json',dict(completed_at=timestamp(),summary=str(EXP/'summary.json')))
        status('complete',summary=str(EXP/'summary.md'))
    except Exception:
        status('failed',error=traceback.format_exc()); raise


if __name__=='__main__': main()
