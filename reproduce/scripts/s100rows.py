"""Seed-100 separate-branch run: LaTeX rows for the UFD / Self-Synthesis main tables, plus the
seeds 1-3 and 1-3+100 means for comparison. Reads results/progan_independent/independent_s*.json."""
import json
import statistics as st

R = 'results/progan_independent/independent_s{}.json'
UFD = ['ProGAN', 'CycleGAN', 'BigGAN', 'StyleGAN', 'GauGAN', 'StarGAN', 'DeepFakes', 'Guided',
       'LDM-200', 'LDM-200cfg', 'LDM-100', 'GLIDE-100-27', 'GLIDE-50-27', 'GLIDE-100-10', 'DALLE']
SS = ['AttGAN', 'BEGAN', 'CramerGAN', 'InfoMaxGAN', 'MMDGAN', 'RelGAN', 'S3GAN', 'SNGAN', 'STGAN']
M = ['PiD', 'BCPR', 'MORD']
load = lambda s: json.load(open(R.format(s)))
d = load(100)

print('== seed 100 per-subset rows (Acc / AP, %)')
for m in M:
    acc = [d['ufd']['per_subset'][g][m][0] * 100 for g in UFD]
    ap = [d['ufd']['per_subset'][g][m][1] * 100 for g in UFD]
    print(f'UFD Acc {m:5s}', ' & '.join(f'{v:.2f}' for v in acc), '&', f"{d['ufd']['summary'][m]['mAcc']*100:.2f}")
    print(f'UFD AP  {m:5s}', ' & '.join(f'{v:.2f}' for v in ap), '&', f"{d['ufd']['summary'][m]['mAP']*100:.2f}")
for m in M:
    cells = []
    for g in SS:
        a, p = d['selfsyn']['per_subset'][g][m]
        cells += [f'{a*100:.1f}', f'{p*100:.1f}']
    s = d['selfsyn']['summary'][m]
    print(f'SS {m:5s}', ' & '.join(cells), '&', f"{s['mAcc']*100:.1f} & {s['mAP']*100:.1f}")

print('\n== summary by seed (mAcc / mAP; MORD-PiD, MORD-BCPR mAcc with CI)')
runs = {s: load(s) for s in (1, 2, 3, 100)}
for b in ('ufd', 'selfsyn'):
    print(f'-- {b}')
    for s, r in runs.items():
        S = r[b]['summary']
        ci = lambda k: '[{:.2f}, {:.2f}]'.format(*(x * 100 for x in S[k]['mAcc_ci']))
        print(f"s{s:<4} " + '  '.join(f"{m} {S[m]['mAcc']*100:.2f}/{S[m]['mAP']*100:.2f}" for m in M)
              + f"  M-P {S['MORD-PiD']['mAcc']*100:+.2f} {ci('MORD-PiD')}  M-B {S['MORD-BCPR']['mAcc']*100:+.2f} {ci('MORD-BCPR')}")
    for seeds in ((1, 2, 3), (1, 2, 3, 100)):
        out = []
        for k in M + ['MORD-PiD', 'MORD-BCPR']:
            for met in ('mAcc', 'mAP'):
                v = [runs[s][b]['summary'][k][met] * 100 for s in seeds]
                out.append(f'{k} {met} {st.mean(v):.2f}±{st.stdev(v):.2f}')
        print(f'mean {seeds}:', ' | '.join(out))
