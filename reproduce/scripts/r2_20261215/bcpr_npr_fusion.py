"""Requested posthoc BCPR+NPR comparison on the completed symmetric256 joint pass."""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from paired_comparisons import bootstrap_stratified
from followup_spec import save_json

FAMILIES={'Clean':['clean'],'JPEG':['jpeg_95','jpeg_85','jpeg_75'],
          'Blur':['blur_0.5','blur_1.0','blur_2.0'],
          'Noise':['noise_0.01','noise_0.02','noise_0.05'],
          'Resize':['resize_0.5','resize_0.7']}
PERTURBED=sum([v for k,v in FAMILIES.items() if k!='Clean'],[])
FAMILIES['Mean11']=PERTURBED


def main():
    p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=5000)
    p.add_argument('--folder',default='logits/r2_symmetric_baselines')
    p.add_argument('--out',default='results/r2_20261215/bcpr_npr_symmetric256')
    a=p.parse_args()
    methods=['BCPR','NPR','BCPR+NPR','PiD+NPR','MORD','UnivFD']
    result={'protocol':'Symmetric256, shared joint inference on 12800 images, 8 generators, 800/class/generator, clean plus 11 perturbations.',
        'fusion':'Arithmetic mean of two sigmoid probabilities; fixed 0.5 decision threshold. No fitting on validation or test.',
        'interpretation':'Posthoc comparison requested after inspecting the original results; not a preregistered replacement model.',
        'uncertainty':'Paired generator/class-stratified bootstrap of base image identities, keeping all 11 perturbations together and the three trained seed pairs fixed; seed spread separate.',
        'seeds':{},'summary':{},'comparisons':[]}
    correctness=[];base=None
    for seed in (1,2,3):
        sources={m:np.load(Path(a.folder)/f'r2_symtab_{m}_s{seed}.npz',allow_pickle=False)
                 for m in ('bcpr','pid','npr','univfd')}
        b=sources['bcpr']
        if base is None:base=b
        for d in list(sources.values())+[base]:
            for key in ('labels','paths','conditions','gens','gen_names'):
                assert np.array_equal(d[key],b[key]),(seed,key)
        y=b['labels'];assert len(y)==12800
        assert set(b['conditions'])==set(['clean']+PERTURBED)
        for g in np.unique(b['gens']):
            for label in (0,1):assert ((b['gens']==g)&(y==label)).sum()==800
        row={'methods':{m:{} for m in methods},'bcpr_npr_fusion_changes':{},
             'sources':{m:str(Path(a.folder)/f'r2_symtab_{m}_s{seed}.npz') for m in sources}}
        correct={}
        for c in ['clean']+PERTURBED:
            probs={m:expit(d['logits_'+c].ravel().astype(float)) for m,d in sources.items()}
            assert all(np.isfinite(v).all() for v in probs.values())
            scores={'BCPR':probs['bcpr'],'NPR':probs['npr'],
                'BCPR+NPR':(probs['bcpr']+probs['npr'])/2,
                'PiD+NPR':(probs['pid']+probs['npr'])/2,
                'MORD':(probs['bcpr']+probs['pid'])/2,'UnivFD':probs['univfd']}
            correct[c]={m:(v>.5)==y for m,v in scores.items()}
            for m,v in scores.items():
                good=correct[c][m]
                row['methods'][m][c]={'accuracy':float(good.mean()*100),
                    'auroc':float(roc_auc_score(y,v)*100),
                    'real_accuracy':float(good[y==0].mean()*100),
                    'fake_accuracy':float(good[y==1].mean()*100)}
            n=correct[c]['NPR'];f=correct[c]['BCPR+NPR']
            row['bcpr_npr_fusion_changes'][c]={'recovers_npr_errors':int((~n&f).sum()),
                'loses_npr_correct':int((n&~f).sum()),'net_correct':int(f.sum()-n.sum())}
        for m in methods:
            row['methods'][m]['families']={fam:float(np.mean([row['methods'][m][c]['accuracy'] for c in cs]))
                                          for fam,cs in FAMILIES.items()}
        result['seeds'][str(seed)]=row;correctness.append(correct)
    for m in methods:
        result['summary'][m]={}
        for fam in FAMILIES:
            values=[result['seeds'][str(s)]['methods'][m]['families'][fam] for s in (1,2,3)]
            result['summary'][m][fam]={'mean':float(np.mean(values)),
                                     'seed_sd':float(np.std(values,ddof=1)),'per_seed':values}
    rng=np.random.default_rng(20261218)
    for baseline in ('NPR','PiD+NPR','MORD','UnivFD'):
        for subset,cs in [('Clean',['clean']),('Mean11',PERTURBED)]:
            values=np.array([np.mean([r[c]['BCPR+NPR'].astype(float)-r[c][baseline].astype(float) for c in cs],axis=0) for r in correctness])
            per_image=values.mean(axis=0)
            ci=bootstrap_stratified(per_image,y,b['gens'],a.draws,rng)
            result['comparisons'].append({'comparison':'BCPR+NPR - '+baseline,'subset':subset,
                'difference_pp':float(per_image.mean()*100),'ci95_pp':[float(v*100) for v in ci],
                'per_seed_difference_pp':(values.mean(axis=1)*100).tolist(),
                'seed_difference_sd_pp':float(values.mean(axis=1).std(ddof=1)*100)})
    lines=['# BCPR + NPR: symmetric256, three seeds','',result['protocol'],result['fusion'],
           result['interpretation'],'','| Method | '+' | '.join(FAMILIES)+' |','|---|'+'---:|'*len(FAMILIES)]
    for m in methods:
        cells=[f"{result['summary'][m][f]['mean']:.2f} ± {result['summary'][m][f]['seed_sd']:.2f}" for f in FAMILIES]
        lines.append('| '+m+' | '+' | '.join(cells)+' |')
    lines+=['','| Comparison | Subset | Difference (pp) | 95% paired image CI (pp) |','|---|---|---:|---:|']
    for r in result['comparisons']:
        ci=r['ci95_pp'];lines.append(f"| {r['comparison']} | {r['subset']} | {r['difference_pp']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    lines+=['',result['uncertainty'],'','| Seed | BCPR+NPR Clean | BCPR+NPR Mean11 |','|---:|---:|---:|']
    for s in (1,2,3):
        row=result['seeds'][str(s)]['methods']['BCPR+NPR']['families']
        lines.append(f"| {s} | {row['Clean']:.2f} | {row['Mean11']:.2f} |")
    lines+=['','| Condition | '+' | '.join(methods)+' |','|---|'+'---:|'*len(methods)]
    for c in ['clean']+PERTURBED:
        values=[np.mean([result['seeds'][str(s)]['methods'][m][c]['accuracy'] for s in (1,2,3)]) for m in methods]
        lines.append('| '+c+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    out=Path(a.out);save_json(out.with_suffix('.json'),result)
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
