import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from followup_spec import save_json

results={};lines=['# Frozen symmetric256 models: test-resolution sensitivity','',
    'All models retain their training checkpoints. Same full source framing and JPEG references; residual detector input side varies. UnivFD retains CLIP preprocessing. This measures test-size shift, not matched retraining.','',
    'The 256 point reuses completed joint baseline inference (batch16), verified to have identical cached inputs and equivalent transforms; 384/512 use batch8.','',
    '| Side | Method | Clean mean±SD (%) | Mean11 mean±SD (%) |','|---:|---|---:|---:|']
for side in (256,384,512):
    scores={m:[] for m in ('BCPR','PiD','MORD','npr','freqnet','univfd')}
    for seed in (1,2,3):
        folder=Path(f'logits/r2_resolution_{side}_s{seed}')
        data={m:np.load(folder/f'{m}_s{seed}.npz',allow_pickle=False) for m in ('bcpr','pid','npr','freqnet','univfd')}
        base=data['bcpr'];y=base['labels'];conditions=[str(c) for c in base['conditions']]
        for d in data.values():
            for k in ('paths','labels','conditions'):assert np.array_equal(d[k],base[k])
        per={m:{} for m in scores}
        for c in conditions:
            probs={m:expit(d['logits_'+c].ravel().astype(float)) for m,d in data.items()}
            probs['MORD']=(probs['bcpr']+probs['pid'])/2
            for m,p in probs.items():per[{'bcpr':'BCPR','pid':'PiD'}.get(m,m)][c]=float(((p>.5)==y).mean()*100)
        for m,row in per.items():scores[m].append(dict(row,mean11=float(np.mean([v for c,v in row.items() if c!='clean']))))
    results[str(side)]=scores
    for m,rows in scores.items():
        cells=[]
        for c in ('clean','mean11'):
            a=[r[c] for r in rows];cells.append(f'{np.mean(a):.2f} ± {np.std(a,ddof=1):.2f}')
        lines.append(f'| {side} | {m} | '+' | '.join(cells)+' |')
out=Path('results/r2_20261215/resolution_curve')
save_json(out.with_suffix('.json'),{'results':results,'manifest':json.loads(Path('/mnt/data/reviewcode_data/r2_resolution_curve/manifest.json').read_text()),
    'point256_reuse':json.loads(Path('results/r2_20261215/resolution_256_reuse.json').read_text())})
out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
