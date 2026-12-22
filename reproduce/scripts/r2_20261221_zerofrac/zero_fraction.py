"""Post hoc frozen-operator check (no training), follow-up to r2_20261221_mechanism.
For each coefficient step, how many BCPR coefficients Z = Vq^T Xc are quantized to zero
(|Z| < step/2)?  For such a coefficient the residual Z - Q(Z) equals Z itself, i.e. local
content along that PCA axis, rather than a sub-step remainder.

Reported per PCA component (1 = largest variance) and per class:
  zero_frac        fraction of coefficients with Q(Z) == 0
  zero_frac_nonflat  same, excluding exactly flat coefficients (|Z| < 1e-7, e.g. flat blocks)
  zero_energy      share of the coefficient-quantization energy sum (Z-Q(Z))^2 that comes from
                   zeroed coefficients
  median_absZ_over_step  median |Z| / step
Operator and preprocessing identical to mechanism_check.py (FM test images, Resize 256)."""
import sys, glob, json, numpy as np, torch
from PIL import Image
import torchvision.transforms as T
torch.set_grad_enabled(False)
root = '/mnt/data/reviewcode_data/encctrl/v1/test'
N_PER = 25                                    # per generator and class -> 8 x 2 x 25 = 400 images
gens = sorted(d.split('/')[-1] for d in glob.glob(f'{root}/*'))
tf = T.Compose([T.Resize((256, 256)), T.ToTensor()])
def tile(im):
    w, h = im.size
    if w >= 256 and h >= 256: return im
    nx, ny = -(-256 // w), -(-256 // h); out = Image.new('RGB', (w * nx, h * ny))
    for i in range(nx):
        for j in range(ny): out.paste(im, (i * w, j * h))
    return out
def coeffs(x, qv=0.01, k=4):
    B, C, H, W = x.shape
    p = torch.nn.functional.unfold(x, k, stride=k); nb = p.shape[-1]
    p = p.view(B, C, k * k, nb).permute(0, 3, 1, 2).reshape(-1, 3, k * k)
    Xc = p - p.mean(2, keepdim=True)
    ev, V = torch.linalg.eigh(torch.bmm(Xc, Xc.transpose(1, 2)) / (k * k - 1))
    V = torch.gather(V, 2, torch.argsort(ev, 1, descending=True).unsqueeze(1).expand(-1, 3, -1))
    if qv: V = torch.round(V / qv) * qv
    return torch.bmm(V.transpose(1, 2), Xc)          # (blocks, 3 components, 16 pixels)
SIG = (0.08, 0.02, 0.01)
cfgs = {'q_0.012': dict(q=0.012, sp=(0.2, 0.05, 0.05)), 'default_q_0.024': dict(q=0.024, sp=(0.2, 0.05, 0.05)),
        'q_0.048': dict(q=0.048, sp=(0.2, 0.05, 0.05)),
        'third_step_half': dict(q=0.024, sp=(0.2, 0.05, 0.1)), 'third_step_double': dict(q=0.024, sp=(0.2, 0.05, 0.025))}
out = {'n_images': 0, 'generators': gens, 'files': [], 'results': {}}
Zs = {}
for cls in ('0_real', '1_fake'):
    files = []
    for g in gens: files += sorted(glob.glob(f'{root}/{g}/{cls}/*'))[:N_PER]
    out['files'] += files
    x = torch.stack([tf(tile(Image.open(f).convert('RGB'))) for f in files])
    Zs[cls] = torch.cat([coeffs(x[i:i + 50]) for i in range(0, len(x), 50)])
out['n_images'] = len(out['files'])
for name, c in cfgs.items():
    steps = [c['q'] * s / sp for s, sp in zip(SIG, c['sp'])]
    row = {'effective_steps': [round(s, 5) for s in steps]}
    for cls, Z in Zs.items():
        for j in range(3):
            z = Z[:, j, :].reshape(-1); st = steps[j]
            zq = torch.round(z / st) * st; zero = zq == 0; nonflat = z.abs() >= 1e-7
            e = (z - zq) ** 2
            row[f'{cls}_comp{j + 1}'] = {
                'zero_frac': float(zero.float().mean()),
                'zero_frac_nonflat': float(zero[nonflat].float().mean()),
                'flat_frac': float((~nonflat).float().mean()),
                'zero_energy': float(e[zero].sum() / e.sum()),
                'median_absZ_over_step': float((z.abs() / st).median())}
    out['results'][name] = row
print(json.dumps(out['results'], indent=1))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
