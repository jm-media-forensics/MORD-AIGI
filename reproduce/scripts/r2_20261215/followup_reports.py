"""Existing-output analyses; validation-only fitting and explicit paired inference."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from paired_comparisons import bootstrap_stratified
from posthoc_metrics import metrics, fit_temperature, threshold_from_validation, rates_and_precision
from followup_spec import save_json


def read(folder, tag):
    return np.load(Path(folder)/(tag+'.npz'), allow_pickle=False)


def aligned(a, b):
    for key in ('paths', 'labels', 'conditions'):
        assert np.array_equal(a[key], b[key]), key


def probability(d, condition):
    return expit(d['logits_'+condition].ravel().astype(float))


def measured(p, y):
    return dict(metrics(p, y), auroc=float(roc_auc_score(y, p)),
                real_accuracy=float(((p > .5) == y)[y == 0].mean()),
                fake_accuracy=float(((p > .5) == y)[y == 1].mean()),
                predicted_fake=float((p > .5).mean()))


def write_report(name, result):
    out = Path('results/r2_20261215')/name
    save_json(out.with_suffix('.json'), result)
    lines = ['# '+name, '', result['note'], '',
             '| Seed | Model | Clean accuracy (%) | Mean perturbed accuracy (%) |',
             '|---:|---|---:|---:|']
    for seed, item in result['seeds'].items():
        for method in item['conditions']['clean']:
            c = item['conditions']
            clean = c['clean'][method]['accuracy']*100
            degraded = [r[method]['accuracy']*100 for k, r in c.items() if k != 'clean']
            mean = f'{np.mean(degraded):.2f}' if degraded else 'n/a'
            lines.append(f'| {seed} | {method} | {clean:.2f} | {mean} |')
    if result.get('paired_comparisons'):
        lines += ['', '| Comparison | Subset | Difference (pp) | 95% paired image CI (pp) |',
                  '|---|---|---:|---:|']
        for r in result['paired_comparisons']:
            ci = r['ci95_pp']
            lines.append(f"| {r['comparison']} | {r['subset']} | {r['difference_pp']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    lines += ['', 'Full per-condition AUROC, class accuracies, calibration, operating points and per-generator data, when applicable, are in the accompanying JSON.']
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)


def symmetric():
    final = Path('results/r2_20261215/symmetric_baselines_done.txt').exists()
    folder = 'logits/r2_symmetric_baselines' if final else 'logits/r2_symtab_aggr_s123'
    result = {'note': 'Symmetric256. Fusion/temperature/thresholds fit on source-generator validation only. '+
              ('All detectors share each seed joint inference; paired CIs condition on the three trained seeds.' if final else
               'Preliminary branch-only report; final joint baseline inference pending.'), 'seeds': {}}
    paired = []
    for seed in (1, 2, 3):
        b, p = [read(folder, f'r2_symtab_{m}_s{seed}') for m in ('bcpr', 'pid')]
        aligned(b, p)
        vb, vp = [read('logits/r2_followup_symval', f'val_{m}_s{seed}') for m in ('bcpr', 'pid')]
        aligned(vb, vp)
        y, vy = b['labels'], vb['labels']
        tb, tp = [fit_temperature(d['logits_clean'].ravel(), vy) for d in (vb, vp)]
        grid = np.linspace(0, 1, 21)
        def choose(conditions):
            scores = [np.mean([((w*probability(vb,c)+(1-w)*probability(vp,c) > .5) == vy).mean()
                               for c in conditions]) for w in grid]
            best = np.flatnonzero(np.asarray(scores) == np.max(scores))
            return float(grid[min(best, key=lambda j: abs(grid[j]-.5))])
        wc = choose(['clean'])
        wr = choose([str(c) for c in vb['conditions']])
        val_equal = (probability(vb,'clean')+probability(vp,'clean'))/2
        thresholds = {str(f): threshold_from_validation(val_equal,vy,f) for f in (.01,.05)}
        item = {'temperature_bcpr': tb, 'temperature_pid': tp,
                'clean_validation_bcpr_weight': wc, 'mixed_validation_bcpr_weight': wr,
                'mixed_validation_objective': 'mean accuracy over clean and the 11 prespecified validation perturbations',
                'thresholds': thresholds, 'conditions': {}, 'per_generator': {}, 'composed': {}, 'fusion_errors': {}}
        baselines = {}
        if final:
            for method in ('npr','freqnet','univfd'):
                d = read(folder,f'r2_symtab_{method}_s{seed}')
                aligned(b,d)
                baselines[method] = d
        correct_arrays = {}
        for c0 in b['conditions']:
            c = str(c0)
            bp, pp = probability(b,c), probability(p,c)
            pred = {'BCPR':bp,'PiD':pp,'MORD':(bp+pp)/2,
                    'MORD_temperature':(expit(b['logits_'+c].ravel()/tb)+expit(p['logits_'+c].ravel()/tp))/2,
                    'MORD_clean_weight':wc*bp+(1-wc)*pp,
                    'MORD_mixed_weight':wr*bp+(1-wr)*pp}
            for method, d in baselines.items():
                pred[method] = probability(d,c)
            if 'npr' in baselines:
                pred['PiD+NPR'] = (pp+pred['npr'])/2
            item['conditions'][c] = {m:measured(z,y) for m,z in pred.items()}
            for rate, threshold in thresholds.items():
                item['conditions'][c]['MORD'].setdefault('operating_points',{})[rate] = rates_and_precision(pred['MORD'],y,threshold)
            item['per_generator'][c] = {str(name):{m:measured(z[b['gens']==gi],y[b['gens']==gi])
                       for m,z in pred.items()} for gi,name in enumerate(b['gen_names'])}
            cb, cp, cf = bp>.5, pp>.5, pred['MORD']>.5
            eb, ep = cb!=y, cp!=y
            item['fusion_errors'][c] = {'recover_bcpr':int((eb&(cf==y)).sum()),
                'lose_bcpr':int((~eb&(cf!=y)).sum()),
                'error_jaccard':float((eb&ep).sum()/max(1,(eb|ep).sum())),
                'label_aware_oracle_accuracy':float((~eb|~ep).mean()),
                'oracle_note':'Uses true labels; not an operational fusion method.'}
            correct_arrays[c] = {m:(z>.5)==y for m,z in pred.items()}
        cb, cp = [read('logits/r2_followup_symcomposed',f'sym_{m}_s{seed}') for m in ('bcpr','pid')]
        aligned(cb,cp)
        for c0 in cb['conditions']:
            c=str(c0); bp,pp=probability(cb,c),probability(cp,c)
            item['composed'][c]={m:measured(z,cb['labels']) for m,z in {
                'BCPR':bp,'PiD':pp,'MORD':(bp+pp)/2,
                'MORD_clean_weight':wc*bp+(1-wc)*pp,'MORD_mixed_weight':wr*bp+(1-wr)*pp}.items()}
        result['seeds'][str(seed)] = item
        paired.append(correct_arrays)
    if final:
        result['paired_comparisons']=[]
        rng=np.random.default_rng(20261217)
        for baseline in ('BCPR','PiD','npr','freqnet','univfd','PiD+NPR'):
            for subset, cs in [('clean',['clean']),('mean11',[str(c) for c in b['conditions'] if c!='clean'])]:
                per_seed=np.array([np.mean([r[c]['MORD'].astype(float)-r[c][baseline].astype(float) for c in cs],axis=0) for r in paired])
                per_image=per_seed.mean(axis=0)
                ci=bootstrap_stratified(per_image,y,b['gens'],5000,rng)
                result['paired_comparisons'].append({'comparison':'MORD-'+baseline,'subset':subset,
                    'difference_pp':float(per_image.mean()*100),'ci95_pp':[v*100 for v in ci],
                    'per_seed_difference_pp':(per_seed.mean(axis=1)*100).tolist(),
                    'seed_difference_sd_pp':float(per_seed.mean(axis=1).std(ddof=1)*100)})
    # Numeric calibration spread is kept separate from test-image CIs.
    result['calibration_summary']={}
    first=result['seeds']['1']['conditions']
    for c in first:
        result['calibration_summary'][c]={}
        for method in first[c]:
            result['calibration_summary'][c][method]={k:{'mean':float(np.mean(v)), 'seed_sd':float(np.std(v,ddof=1))}
                for k in ('ece','brier','nll','accuracy','auroc')
                for v in [[result['seeds'][str(s)]['conditions'][c][method][k] for s in (1,2,3)]]}
    write_report('symmetric_posthoc_final' if final else 'symmetric_posthoc_preliminary',result)


def grouped(mode):
    result={'note':{'noise':'Matched symmetric256 training; only training noise augmentation is disabled. Default and ablation share each joint test pass.',
                    'wild':'Zero-shot from GenImage checkpoints to the entire WildRF test split. No WildRF-specific training, validation, model selection, or temperature fitting. Common lossless resize256 cache; no added JPEG.',
                    'development':'Retrospective generator-disjoint parameter-selection verification. BigGAN development and SD1.4 training generators excluded from evaluation; not a new untouched benchmark.'}[mode], 'seeds':{}}
    selection=json.loads(Path('results/r2_20261215/development_selection.json').read_text()) if mode=='development' else None
    for seed in (1,2,3):
        folder={'noise':f'logits/r2_noise_ablation_s{seed}','wild':f'logits/r2_zeroshot_wild_s{seed}',
                'development':f'logits/r2_dev_selected_s{seed}'}[mode]
        methods={}
        if mode=='noise':
            for kind in ('default','noiseoff'):
                for branch in ('bcpr','pid'):
                    methods[f'{kind}_{branch}']=read(folder,f'{kind}_{branch}_s{seed}')
        elif mode=='wild':
            for kind in ('sym','v1'):
                for branch in ('bcpr','pid'):
                    methods[f'{kind}_{branch}']=read(folder,f'wild_{kind}_{branch}_s{seed}')
            for m in ('npr','univfd'):
                methods[m]=read(folder,f'wild_{m}_s{seed}')
        else:
            for tag in ('default_bcpr','selected_bcpr','pid'):
                methods[tag]=read(folder,f'{tag}_s{seed}')
        base=next(iter(methods.values()))
        for d in methods.values(): aligned(base,d)
        item={'conditions':{},'per_generator':{}}
        for c0 in base['conditions']:
            c=str(c0); y=base['labels']
            probs={m:probability(d,c) for m,d in methods.items()}
            if mode in ('wild','noise'):
                for kind in (('sym','v1') if mode=='wild' else ('default','noiseoff')):
                    probs[kind+'_MORD']=(probs[kind+'_bcpr']+probs[kind+'_pid'])/2
            else:
                for kind in ('default','selected'):
                    probs[kind+'_MORD']=(probs[kind+'_bcpr']+probs['pid'])/2
            item['conditions'][c]={m:measured(p,y) for m,p in probs.items()}
            item['per_generator'][c]={str(name):{m:measured(p[base['gens']==g],y[base['gens']==g]) for m,p in probs.items()}
                for g,name in enumerate(base['gen_names'])}
        result['seeds'][str(seed)]=item
    if selection: result['selection']=selection
    write_report({'noise':'noise_augmentation_control','wild':'wildrf_zero_shot','development':'generator_disjoint_verification'}[mode],result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['symmetric','noise','wild','development'],required=True)
    a=p.parse_args()
    symmetric() if a.mode=='symmetric' else grouped(a.mode)
