from pathlib import Path
import numpy as np,json
root=Path(__file__).resolve().parent
L=root/'logits'
def pair(folder,fmt,n):
 b,p=[np.load(L/folder/(fmt.format(m=m)+'.npz')) for m in ['bcpr','pid']]
 for k in ['labels','paths','conditions']:assert np.array_equal(b[k],p[k])
 assert len(b['labels'])==n
 for m,a in zip(['bcpr','pid'],[b,p]):assert f'{m}_encv1agg_s{i}/model_last.pth' in str(a['checkpoint'])
 return b,p
def values(pair,c):
 b,p=pair
 return [a['logits_'+c].ravel().astype(float) for a in pair]+[b['labels'].ravel()]
def prob(x):return 1/(1+np.exp(-x))
def acc(x,z,y,w):return 100*np.mean(((w*prob(x)+(1-w)*prob(z))>0.5)==y)
def select(v,conds):
 grid=np.linspace(0,1,21)
 scores=[np.mean([acc(*values(v,c),w) for c in conds]) for w in grid]
 return float(grid[min(np.flatnonzero(scores==np.max(scores)),key=lambda j:abs(grid[j]-.5))]),scores
out={};data=[]
for i in range(1,4):
 v=pair('exp22_v1_mix',f'{{m}}_s{i}',1200)
 old=pair('r2_v1_val_s123',f'r2_val_{{m}}_s{i}',1200)
 assert np.array_equal(v[0]['paths'],old[0]['paths'])
 cs=v[0]['conditions'];assert len(cs)==12 and cs[0]=='clean' and not any('+' in c for c in cs)
 wc,_=select(old,['clean']);wm,curve=select(v,cs)
 print(i,wc,wm,select(v,['clean'])[0],max(curve))
 assert wc==[.5,.4,.5][i-1]
 out[i]=dict(clean=wc,mixed=wm,validation_curve=curve,conditions=list(cs))
(root/'exp22_weights.json').write_text(json.dumps(out,indent=2))
for i in range(1,4):
 t=pair('encctrl_v1_aggr','{m}_encv1agg'+('' if i==1 else f'_s{i}'),12800)
 u=pair('composed_v1_aggr3',f'{{m}}_s{i}',12800)
 assert np.array_equal(t[0]['paths'],u[0]['paths'])
 assert list(t[0]['conditions'])==list(cs)
 rows={}
 for pair0 in [t,u]:
  for c in pair0[0]['conditions']:
   if c in rows:continue
   x,z,y=values(pair0,c);P=(z>0)==y;F=(x+z>0)==y
   rows[c]=[100*((x>0)==y).mean(),100*P.mean(),100*F.mean(),acc(x,z,y,out[i]['clean']),acc(x,z,y,out[i]['mixed']),100*(~P&F).mean(),100*(P&~F).mean()]+[100*((x>0)==y)[y==j].mean() for j in (0,1)]
 for k,conds in [('mean11',cs[1:]),('mean7',u[0]['conditions'][1:])]:rows[k]=np.mean([rows[c] for c in conds],axis=0).tolist()
 data.append(rows)
avg={c:np.mean([d[c] for d in data],axis=0).tolist() for c in rows}
for k,a in avg.items():print(k,*['%.2f'%v for v in a])
(root/'exp22_results.json').write_text(json.dumps(dict(columns='BCPR PiD equal clean_weight mixed_weight corrected introduced BCPR_real BCPR_fake'.split(),seeds=data,mean=avg),indent=2))

