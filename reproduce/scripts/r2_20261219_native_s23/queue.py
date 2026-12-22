import json,sys,subprocess,fcntl,time,os,statistics
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent
lock=(D/'queue.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
base={'raw':'r2_20261218_resize_ablation','v1':'r2_20261219_v1_native'}
jobs={}
for i in [2,3]:
 for fmt,old in base.items():
  name=f'{fmt}_s{i}'
  folder=D/name
  folder.mkdir(exist_ok=True)
  s=(R/old/'run_native_seed1.py').read_text(encoding='utf-8-sig')
  for a,b in [(old,D.name+'/'+name),('_s1',f'_s{i}'),('seed=1',f'seed={i}'),('seed 1',f'seed {i}'),('seed-1',f'seed-{i}'),("'--seed','1'",f"'--seed','{i}'"),('EXP-20','EXP-23'),('EXP-21','EXP-23'),('assert ck[\'epoch\']',f"assert ck['seed']=={i}; assert ck['epoch']")]:
   s=s.replace(a,b)
  assert f"'--seed','{i}'" in s and f'_{fmt}_native_clean_%s_s{i}' in s
  compile(s,name,'exec')
  (folder/'run.py').write_text(s)
  jobs[name]='queued'
def save():
 p=D/'queue.tmp';p.write_text(json.dumps(dict(pid=os.getpid(),jobs=jobs,updated=time.ctime()),indent=2));p.replace(D/'queue.json')
for name in jobs:
 folder=D/name
 jobs[name]='running';save()
 with (folder/'runner.log').open('a') as f:
  rc=subprocess.call([sys.executable,'-u',str(folder/'run.py')],stdout=f,stderr=subprocess.STDOUT,cwd=R)
 jobs[name]='complete' if rc==0 and (folder/'done.json').exists() else 'failed';save()
if set(jobs.values())=={'complete'}:
 results={}
 for fmt,old in base.items():
  runs=[json.loads((p/'summary.json').read_text())['results'] for p in [R/old,D/(fmt+'_s2'),D/(fmt+'_s3')]]
  for key in runs[0]:
   for m in ['BCPR','PiD','MORD']:
    xs=[run[key][m]['accuracy'] for run in runs]
    results[fmt+'/'+key+'/'+m]=dict(seeds=xs,mean=statistics.mean(xs),sd=statistics.stdev(xs))
 (D/'summary_3seeds.json').write_text(json.dumps(results,indent=2))
