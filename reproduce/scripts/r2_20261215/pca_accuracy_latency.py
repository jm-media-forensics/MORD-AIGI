"""PCA scope timing, with explicit equivalence checks before optimized timing."""
import json
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import branch_model as bm
from followup_spec import SYM, save_json


def efficient_image_residual(img,cfg):
    c=dict(bm.BCPR_DEFAULT,**cfg);k=c.get('block',4);q=c.get('q',.024)
    x=img.float();B,C,H,W=x.shape
    patches=F.unfold(x,kernel_size=k,stride=k);nb=patches.shape[-1]
    patches=patches.view(B,C,k*k,nb).permute(0,3,1,2).reshape(-1,3,k*k)
    mu=patches.mean(2,keepdim=True);xc=patches-mu
    xi=x.reshape(B,3,-1);xi=xi-xi.mean(2,keepdim=True)
    cov=torch.bmm(xi,xi.transpose(1,2))/(xi.shape[2]-1)
    vals,v=torch.linalg.eigh(cov)
    idx=torch.argsort(vals,dim=1,descending=True)
    v=torch.gather(v,2,idx.unsqueeze(1).expand(-1,3,-1))
    if c['quant_v']:v=torch.round(v/c['q_v'])*c['q_v']
    v=v.repeat_interleave(nb,0)
    z=torch.bmm(v.transpose(1,2),xc)
    s=torch.tensor(c['sigma'],device=x.device).view(1,3,1)
    sp=torch.tensor(c['sigma_p'],device=x.device).view(1,3,1)
    zq=torch.round(z/s*sp/q)*q*s/sp
    xq=torch.bmm(v,zq)+mu
    xq=xq.view(B,nb,3,k*k).permute(0,2,3,1).reshape(B,3*k*k,nb)
    return img-F.fold(xq,(H,W),kernel_size=k,stride=k).to(img.dtype)


def timing(fn,x):
    for _ in range(5):fn(x)
    torch.cuda.synchronize()
    times=[]
    for _ in range(20):
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record();fn(x);end.record();torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return {'median_ms_per_batch':float(np.median(times)),
            'median_ms_per_image':float(np.median(times)/len(x)),
            'p10_ms_per_batch':float(np.percentile(times,10)),
            'p90_ms_per_batch':float(np.percentile(times,90))}


def main():
    accuracy_source=Path('results/r2_20261215/variant_sensitivity.json')
    sensitivity=json.loads(accuracy_source.read_text())
    torch.manual_seed(20261217);torch.set_num_threads(4)
    original=bm.bcpr_residual_cfg
    checkpoints={'block':'checkpoints/bcpr_encv1agg_s1/model_last.pth',
                 'image':'checkpoints/bcprv_pca_image_s1/model_last.pth',
                 'fixed':'checkpoints/bcprv_pca_fixed_s1/model_last.pth'}
    models={name:bm.load_branch(path,'bcpr','cuda') for name,path in checkpoints.items()}
    pid=bm.load_branch('checkpoints/pid_encv1agg_s1/model_last.pth','pid','cuda')
    imgs=[]
    for cls in ('0_real','1_fake'):
        for p in sorted((Path(SYM)/'val/stable_diffusion_v_1_4'/cls).glob('*.jpg'))[:16]:
            imgs.append(torch.from_numpy(np.array(Image.open(p).convert('RGB')).copy()).permute(2,0,1).float()/255)
    check=torch.stack(imgs).cuda()
    with torch.inference_mode():
        cfg=models['image'].bcpr_cfg
        r0=original(check,cfg);r1=efficient_image_residual(check,cfg)
        y0=models['image'](check)
        bm.bcpr_residual_cfg=lambda x,c: efficient_image_residual(x,c) if c.get('basis')=='image' else original(x,c)
        y1=models['image'](check)
        bm.bcpr_residual_cfg=original
        residual_error=float((r0-r1).abs().max());logit_error=float((y0-y1).abs().max())
        equivalent=torch.allclose(r0,r1,atol=1e-6,rtol=1e-5) and torch.allclose(y0,y1,atol=1e-5,rtol=1e-5)
        result={'device':torch.cuda.get_device_name(0),'torch':torch.__version__,
                'precision':'float32','input':'256x256 RGB tensors; disk loading excluded',
                'accuracy_source':str(accuracy_source),'accuracy_protocol':'three seeds, V1',
                'image_optimization_check':{'n_real':16,'n_fake':16,'max_residual_error':residual_error,
                    'max_logit_error':logit_error,'passed':bool(equivalent)},'timings':[]}
        for bs in (1,64):
            x=torch.rand(bs,3,256,256,device='cuda')
            for scope,m in models.items():
                cfg=m.bcpr_cfg
                residual=(lambda t:bm.ResNet.pca_block_round_residual_fast_accel_1stRGB_2ndPCA(None,t,.024,block=4)) if cfg is None else (lambda t,c=cfg:original(t,c))
                for op,fn in [('residual',residual),('branch',m),('MORD',lambda t,m=m:(m(t),pid(t)))]:
                    result['timings'].append(dict(scope=scope,batch=bs,operation=op,**timing(fn,x)))
            if equivalent:
                bm.bcpr_residual_cfg=lambda t,c: efficient_image_residual(t,c) if c.get('basis')=='image' else original(t,c)
                for op,fn in [('residual',lambda t:efficient_image_residual(t,models['image'].bcpr_cfg)),
                              ('branch',models['image']),('MORD',lambda t:(models['image'](t),pid(t)))]:
                    result['timings'].append(dict(scope='image_optimized_verified',batch=bs,operation=op,**timing(fn,x)))
                bm.bcpr_residual_cfg=original
        result['paired_accuracy_results']=sensitivity
        out=Path('results/r2_20261215/pca_accuracy_latency')
        save_json(out.with_suffix('.json'),result)
        lines=['# PCA scope accuracy and latency','',f"GPU: {result['device']}; FP32; independent reserved GPU slot.",
               f'Optimized image-basis equivalence on 32 real/fake validation images: {equivalent}.',
               'Three-seed paired accuracy differences are attached in JSON; unchanged original implementations are always timed.','',
               '| Scope | Batch | Operation | Median ms/batch | Median ms/image |','|---|---:|---|---:|---:|']
        for r in result['timings']:
            lines.append(f"| {r['scope']} | {r['batch']} | {r['operation']} | {r['median_ms_per_batch']:.3f} | {r['median_ms_per_image']:.3f} |")
        out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
        print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
