"""Frozen-operator check (no training): split the BCPR residual into
   L  = (I - Vq Vq^T) Xc          basis-rounding leakage (linear in local content)
   Qe = Vq (Z - Q(Z))             coefficient-quantization error
and measure, per setting, the leakage share and how much of each term survives
additive noise (Pearson corr. between the clean and noisy version of the same image).
Noise as in eval_mord_all._noise (sigma on [0,1], 8-bit clip); preprocessing as MORD eval."""
import sys, glob, json, numpy as np, torch
from PIL import Image
import torchvision.transforms as T
torch.set_grad_enabled(False)
root = '/mnt/data/reviewcode_data/encctrl/v1/test'
rng = np.random.default_rng(20261221)
files = []
for g in ('stable_diffusion_v_1_4', 'ADM', 'Midjourney', 'biggan'):
    for c in ('0_real', '1_fake'):
        files += sorted(glob.glob(f'{root}/{g}/{c}/*'))[:8]
tf = T.Compose([T.Resize((256, 256)), T.ToTensor()])
def tile(im):
    w, h = im.size
    if w >= 256 and h >= 256: return im
    nx, ny = -(-256 // w), -(-256 // h); out = Image.new('RGB', (w * nx, h * ny))
    for i in range(nx):
        for j in range(ny): out.paste(im, (i * w, j * h))
    return out
def noisy(im, s):
    a = np.asarray(im, dtype=np.float32) + rng.normal(0, s * 255, (im.size[1], im.size[0], 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
def decompose(x, q=0.024, qv=0.01, sp=(0.2, 0.05, 0.05), sig=(0.08, 0.02, 0.01), k=4):
    B, C, H, W = x.shape
    p = torch.nn.functional.unfold(x, k, stride=k); nb = p.shape[-1]
    p = p.view(B, C, k * k, nb).permute(0, 3, 1, 2).reshape(-1, 3, k * k)
    mu = p.mean(2, keepdim=True); Xc = p - mu
    ev, V = torch.linalg.eigh(torch.bmm(Xc, Xc.transpose(1, 2)) / (k * k - 1))
    V = torch.gather(V, 2, torch.argsort(ev, 1, descending=True).unsqueeze(1).expand(-1, 3, -1))
    if qv: V = torch.round(V / qv) * qv
    Z = torch.bmm(V.transpose(1, 2), Xc)
    s = torch.tensor(sig).view(1, 3, 1); s2 = torch.tensor(sp).view(1, 3, 1)
    Zq = torch.round(Z / s * s2 / q) * q * s / s2
    L = Xc - torch.bmm(V, Z); Qe = torch.bmm(V, Z - Zq)
    R = Xc - (torch.bmm(V, Zq))
    assert torch.allclose(R, L + Qe, atol=1e-6)
    return L.reshape(B, -1), Qe.reshape(B, -1)
def corr(a, b):
    a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)
cfgs = {'default': {}, 'qv_none': dict(qv=0), 'qv_0.005': dict(qv=0.005), 'qv_0.02': dict(qv=0.02),
        'qv_0.05': dict(qv=0.05), 'q_0.012': dict(q=0.012), 'q_0.048': dict(q=0.048),
        'third_step_half': dict(sp=(0.2, 0.05, 0.1)), 'third_step_double': dict(sp=(0.2, 0.05, 0.025))}
ims = [tile(Image.open(f).convert('RGB')) for f in files]
clean = torch.stack([tf(im) for im in ims])
noisy_x = {s: torch.stack([tf(noisy(im, s)) for im in ims]) for s in (0.01, 0.02, 0.05)}
out = {}
for name, c in cfgs.items():
    Lc, Qc = decompose(clean, **c)
    share = float((Lc.norm(dim=1) ** 2 / (Lc.norm(dim=1) ** 2 + Qc.norm(dim=1) ** 2)).mean())
    row = {'leak_energy_share': share}
    for s, xn in noisy_x.items():
        Ln, Qn = decompose(xn, **c)
        row[f'corr_L_{s}'] = float(corr(Lc, Ln).mean()); row[f'corr_Qe_{s}'] = float(corr(Qc, Qn).mean())
    out[name] = row
pid = lambda x: (x - torch.round(x / 0.004) * 0.004).reshape(len(x), -1)
out['PiD'] = {f'corr_Qe_{s}': float(corr(pid(clean), pid(xn)).mean()) for s, xn in noisy_x.items()}
print(json.dumps(out, indent=1))
json.dump({'n_images': len(files), 'files': files, 'results': out}, open(sys.argv[1], 'w'), indent=1)
