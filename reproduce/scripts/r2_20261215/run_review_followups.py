"""Two-host resumable queue; preserves current trainers and shares evaluation GPU slots."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from followup_spec import (SYM,V1,DEVELOPMENT,CANDIDATES,COMPOSED,default_checkpoint,
                           candidate_name,candidate_checkpoint,save_json)
from gpu_lock import gpu_task

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
LOG=ROOT/'logs/r2_20261215'
LOG.mkdir(parents=True,exist_ok=True)
PY=sys.executable
KEY='<cloud-ssh-key>'
HOST='<cloud-host>'
SSH=['ssh','-i',KEY,'-p','<port>','-o','BatchMode=yes','-o','ConnectTimeout=20',HOST]
ROLE=None


def say(message):
    print(time.strftime('%Y-%m-%dT%H:%M:%S%z'),message,flush=True)


def wait_for(check,description):
    say('WAIT '+description)
    while not check():time.sleep(60)
    say('READY '+description)


def run(tag,args,gpu=True,skip=True):
    marker=ROOT/'results/r2_20261215/followup_steps'/f'{tag}.json'
    if skip and marker.exists():return
    say('START '+tag)
    save_json(ROOT/f'r2_20261215/followup_{ROLE}_state.json',{'task':tag,'state':'running','time':time.time()})
    with (LOG/(tag+'.log')).open('a') as log:
        if gpu:
            with gpu_task():subprocess.run([PY,'-u']+args,stdout=log,stderr=subprocess.STDOUT,check=True)
        else:
            subprocess.run([PY,'-u']+args,stdout=log,stderr=subprocess.STDOUT,check=True)
    save_json(marker,{'task':tag,'completed_at':time.time(),'command':[PY]+args})
    say('DONE '+tag)


def train(branch,seed,name,flags=(),cooperative=True):
    out=ROOT/'checkpoints'/name
    if (out/'done.json').exists():return
    args=['r2_20261215/train_branch_resumable.py','--branch',branch,'--seed',str(seed),
          '--name',name,'--dataroot',SYM,'--val_dir',SYM+'/val/stable_diffusion_v_1_4',
          '--classes','stable_diffusion_v_1_4','--batch_size','64','--lr','0.0004',
          '--niter','50','--cropSize','224','--aug_preset','aggressive','--num_threads','8',
          '--save_every','0']+list(flags)
    if not cooperative:
        run('train_'+name,args)
        return
    # Release GPU between five-epoch chunks so the continuing baseline queue
    # can obtain the same lock. Model + optimizer + RNG are restored exactly.
    import torch
    while not (out/'done.json').exists():
        last=-2
        if (out/'train_state_last.pth').exists():
            state=torch.load(out/'train_state_last.pth',map_location='cpu',weights_only=False)
            last=int(state['epoch']);del state
        stop=last+5
        chunk=args+(['--stop_after_epoch',str(stop)] if stop<49 else [])
        run(f'train_{name}_after_{last}',chunk,skip=False)


def evaluate(tag,root,specs,folder,conditions=None,cap=800):
    args=['r2_20261215/eval_symmetric_baselines.py','--test_root',str(root),'--cap',str(cap),
          '--batch_size','16','--num_workers','4','--out_dir',folder]
    if conditions:args+=['--conditions',conditions]
    for kind,name,ckpt in specs:args+=['--model',f'{kind}:{name}:{ckpt}']
    run(tag,args)


def cloud_file(path):
    receipt=Path('results/r2_20261215/cloud3090_shutdown_backup_verified.json')
    if receipt.exists():
        from cloud_shutdown_manifest import sha256
        data=json.loads(receipt.read_text())
        rel=path.removeprefix('/root/reviewcode/') if hasattr(str,'removeprefix') else path[len('/root/reviewcode/'):]
        expected=data.get('manifest',{}).get('files',{}).get(rel)
        archived=Path(data['archive_path'])/rel
        if data.get('backup_verified') and expected and archived.is_file() and sha256(archived)==expected['sha256']:
            return True
    return subprocess.run(SSH+['test -f '+shlex.quote(path)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0


def pull_cloud():
    run('pull_cloud_followups',['r2_20261215/sync_review_followups.py','--once'],gpu=False,skip=False)


def noise_evaluate(seed):
    specs=[]
    for kind in ('default','noiseoff'):
        for branch in ('bcpr','pid'):
            ck=default_checkpoint(branch,seed) if kind=='default' else f'checkpoints/r2_noiseoff_{branch}_s{seed}/model_last.pth'
            specs.append((branch,f'{kind}_{branch}_s{seed}',ck))
    evaluate(f'noise_control_s{seed}',SYM+'/test',specs,f'logits/r2_noise_ablation_s{seed}')


def lab():
    wait_for(lambda:Path('results/r2_20261215/symmetric_baselines_s1_to_s1.md').exists() and
             all(Path(f'logits/r2_symmetric_baselines/r2_symtab_{m}_s{s}.npz').exists()
                        for s in (1,2,3) for m in ('npr','univfd')),
             'current NPR/UnivFD training and individual evaluation; current jobs remain untouched')
    specs=[]
    for s in (1,2,3):
        for b in ('bcpr','pid'):specs.append((b,f'val_{b}_s{s}',default_checkpoint(b,s)))
    evaluate('followup_sym_validation',SYM+'/val',specs,'logits/r2_followup_symval')
    specs=[(b,f'sym_{b}_s{s}',default_checkpoint(b,s)) for s in (1,2,3) for b in ('bcpr','pid')]
    evaluate('followup_sym_composed',SYM+'/test',specs,'logits/r2_followup_symcomposed',COMPOSED)
    run('symmetric_posthoc_preliminary',['r2_20261215/followup_reports.py','--mode','symmetric'],gpu=False)
    specs=[(b,f'r2_val_{b}_s{s}',f'checkpoints/{b}_encv1agg_s{s}/model_last.pth') for s in (1,2,3) for b in ('bcpr','pid')]
    evaluate('followup_v1_validation',V1+'/val',specs,'logits/r2_v1_val_s123','clean')
    run('posthoc_v1_three_seeds',['r2_20261215/posthoc_metrics.py','--out','results/r2_20261215/posthoc_metrics'],gpu=False)
    for s in (1,2,3):
        specs=[]
        for kind in ('sym','v1'):
            for b in ('bcpr','pid'):
                ck=default_checkpoint(b,s) if kind=='sym' else f'checkpoints/{b}_encv1agg_s{s}/model_last.pth'
                specs.append((b,f'wild_{kind}_{b}_s{s}',ck))
        for m in ('npr','univfd'):
            filename='fc_best.pth' if m=='univfd' else 'model_epoch_last.pth'
            specs.append((m,f'wild_{m}_s{s}',f'checkpoints/r2_symtab_{m}_s{s}/{filename}'))
        evaluate(f'zero_shot_wild_s{s}','/mnt/data/reviewcode_data/wildrf256/test',specs,
                 f'logits/r2_zeroshot_wild_s{s}','clean',cap=0)
    run('zero_shot_wild_summary',['r2_20261215/followup_reports.py','--mode','wild'],gpu=False)
    run('pca_accuracy_latency',['r2_20261215/pca_accuracy_latency.py'])
    # Finish the lab development candidates first, so the rented GPU can
    # receive its final selected configuration without waiting for noise s1/s2.
    for name,flags in CANDIDATES:
        if name in ('k2','k8'):train('bcpr',1,candidate_name(name),flags)
    wait_for(lambda:cloud_file('/root/reviewcode/r2_20261215/cloud_development_candidates_done.json'),
             'cloud noise seed3 and development candidates')
    pull_cloud()
    noise_evaluate(3)
    wait_for(lambda:Path(DEVELOPMENT+'/manifest.json').exists(),'development dataset manifest')
    specs=[('bcpr',f'dev_{name}',candidate_checkpoint(name)) for name,_ in CANDIDATES]
    specs.append(('pid','dev_pid',default_checkpoint('pid',1)))
    evaluate('generator_development_candidates',DEVELOPMENT+'/dev',specs,'logits/r2_generator_development','clean',cap=0)
    run('freeze_development_selection',['r2_20261215/select_development_candidate.py'],gpu=False)
    selection=Path('results/r2_20261215/development_selection.json')
    receipt=Path('results/r2_20261215/cloud3090_shutdown_backup_verified.json')
    if receipt.exists():
        from cloud_shutdown_manifest import sha256
        data=json.loads(receipt.read_text())
        expected=data['manifest']['files']['results/r2_20261215/development_selection.json']['sha256']
        if not data.get('backup_verified') or sha256(selection)!=expected:
            raise RuntimeError('Selection differs from the verified powered-off cloud archive')
    else:
        subprocess.run(['scp','-i',KEY,'-P','<port>','-o','BatchMode=yes',str(selection),
                        HOST+':/root/reviewcode/results/r2_20261215/development_selection.json'],check=True)
    chosen=json.loads(selection.read_text())['chosen']
    for s in (1,2):
        for b in ('bcpr','pid'):train(b,s,f'r2_noiseoff_{b}_s{s}',['--disable_noise_aug'])
        noise_evaluate(s)
    run('noise_control_summary',['r2_20261215/followup_reports.py','--mode','noise'],gpu=False)
    if chosen['candidate']!='default':
        train('bcpr',2,f"r2_devsel_{chosen['candidate']}_bcpr_s2",chosen['flags'])
    wait_for(lambda:cloud_file('/root/reviewcode/r2_20261215/cloud_review_followups_done.json'),
             'cloud selected-configuration seed3')
    pull_cloud()
    for s in (1,2,3):
        ck=default_checkpoint('bcpr',s)
        if chosen['candidate']!='default':
            ck=chosen['seed1_checkpoint'] if s==1 else f"checkpoints/r2_devsel_{chosen['candidate']}_bcpr_s{s}/model_last.pth"
        specs=[('bcpr',f'default_bcpr_s{s}',default_checkpoint('bcpr',s)),
               ('bcpr',f'selected_bcpr_s{s}',ck),('pid',f'pid_s{s}',default_checkpoint('pid',s))]
        evaluate(f'generator_disjoint_evaluation_s{s}',DEVELOPMENT+'/evaluation',specs,
                 f'logits/r2_dev_selected_s{s}')
    run('generator_disjoint_summary',['r2_20261215/followup_reports.py','--mode','development'],gpu=False)
    wait_for(lambda:Path('results/r2_20261215/symmetric_baselines_done.txt').exists(),'all baseline joint evaluations')
    run('symmetric_posthoc_final',['r2_20261215/followup_reports.py','--mode','symmetric'],gpu=False)
    # The user narrowed the requested revision to symmetric256; the optional
    # 384/512 test-resolution study is excluded from the completion scope.
    save_json('results/r2_20261215/review_followups_done.json',
              {'completed_at':time.time(),'excluded_by_user':['384/512 resolution curve']})


def cloud():
    wait_for(lambda:Path('r2_20261215/cloud_symmetric_freqnet_done.txt').exists(),
             'current FreqNet seeds1-3; do not interrupt')
    # Two independent processes keep separate optimizers, RNG and checkpoints.
    jobs=[]
    with gpu_task():
        for b in ('bcpr','pid'):
            name=f'r2_noiseoff_{b}_s3'
            if Path(f'checkpoints/{name}/done.json').exists():continue
            args=[PY,'-u','r2_20261215/train_branch_resumable.py','--branch',b,'--seed','3',
                  '--name',name,'--dataroot',SYM,'--val_dir',SYM+'/val/stable_diffusion_v_1_4',
                  '--classes','stable_diffusion_v_1_4','--batch_size','64','--lr','0.0004',
                  '--niter','50','--cropSize','224','--aug_preset','aggressive',
                  '--num_threads','8','--save_every','0','--disable_noise_aug']
            log=(LOG/f'train_{name}.log').open('a')
            say('START '+name)
            jobs.append((name,subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT),log))
        failed=[]
        for name,process,log in jobs:
            if process.wait():failed.append(name)
            log.close()
            say('PROCESS_ENDED '+name)
    # Sequential resume if a concurrent arm runs out of memory.
    for b in ('bcpr','pid'):train(b,3,f'r2_noiseoff_{b}_s3',['--disable_noise_aug'],cooperative=False)
    for name,flags in CANDIDATES:
        if name in ('q012','q048','qv005','qv05'):
            train('bcpr',1,candidate_name(name),flags,cooperative=False)
    save_json('r2_20261215/cloud_development_candidates_done.json',{'completed_at':time.time()})
    wait_for(lambda:Path('results/r2_20261215/development_selection.json').exists(),'frozen lab development selection')
    chosen=json.loads(Path('results/r2_20261215/development_selection.json').read_text())['chosen']
    if chosen['candidate']!='default':
        train('bcpr',3,f"r2_devsel_{chosen['candidate']}_bcpr_s3",chosen['flags'],cooperative=False)
    save_json('r2_20261215/cloud_review_followups_done.json',{'completed_at':time.time()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--role',choices=['lab','cloud'],required=True)
    ROLE=parser.parse_args().role
    with open(f'/tmp/reviewcode_followups_{ROLE}.lock','w') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Follow-up coordinator already running')
        try:
            if ROLE=='lab':
                save_json('r2_20261215/lab_offline_cloud_capable.json',
                          {'schema':1,'pid':os.getpid(),'supports_verified_archive':True,'started_at':time.time()})
            lab() if ROLE=='lab' else cloud()
            save_json(f'r2_20261215/followup_{ROLE}_state.json',{'state':'complete','time':time.time()})
        except Exception as exc:
            save_json(f'r2_20261215/followup_{ROLE}_state.json',{'state':'failed','error':str(exc),'time':time.time()})
            raise
