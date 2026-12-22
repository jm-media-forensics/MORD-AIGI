"""Train NPR/FreqNet with their existing Table 11 recipe and epoch resume."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.path.expanduser('~/MORD-AIGI/NPR'))
import train_npr_paired as npr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=('npr', 'freqnet'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    npr.seed_all(args.seed)
    device = torch.device('cuda')
    out = HERE / 'checkpoints' / args.name
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    train_ds = npr.PairedNPRDataset(str(data/'train/stable_diffusion_v_1_4'), crop=224,
                                  augmentor=npr.RobustAugment(npr.PRESETS['aggressive']))
    val_ds = npr.ValNPRDataset(str(data/'val/stable_diffusion_v_1_4'))
    assert len(train_ds) == 10800 and len(val_ds) == 1200
    train = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4,
                       pin_memory=True, drop_last=True)
    val = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4)
    if args.method == 'npr':
        model = npr.resnet50(num_classes=1).to(device)
        accum = 1
    else:
        from freqnet_model import FreqNetNorm
        model = FreqNetNorm().to(device)
        accum = 2
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0004, betas=(0.9, 0.999))
    criterion = torch.nn.BCEWithLogitsLoss()
    config = dict(vars(args), batch_size=32, lr=0.0004, epochs=50, accum=accum)
    state_path = out/'resume.pth'
    start, best_acc = 0, 0.0
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['config'] != config:
            raise ValueError('Resume configuration differs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start, best_acc = state['epoch']+1, state['best_acc']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        npr.random.setstate(state['python_rng'])
        npr.np.random.set_state(state['numpy_rng'])
        print(f'Resumed from epoch {start-1}', flush=True)
    print(f'{args.method} seed={args.seed} train={len(train_ds)} val={len(val_ds)} '
          f'batch=32 accum={accum} lr=0.0004 epochs=50 constant_lr final_checkpoint', flush=True)
    for epoch in range(start, 50):
        model.train()
        began, loss_sum = time.time(), 0.0
        for clean, aug, labels in train:
            optimizer.zero_grad()
            labels = labels.float().view(-1, 1)
            for c, a, y in zip(clean.chunk(accum), aug.chunk(accum), labels.chunk(accum)):
                c, a, y = c.to(device), a.to(device), y.to(device)
                loss = (criterion(model(c), y)+criterion(model(a), y))/accum
                loss.backward()
                loss_sum += loss.item()
            optimizer.step()
        message = f'epoch {epoch} loss={loss_sum/len(train):.4f} seconds={time.time()-began:.0f}'
        if epoch % 5 == 0 or epoch == 49:
            acc, ap = npr.validate(model, val, device)
            message += f' val_acc={acc*100:.2f} val_ap={ap*100:.2f}'
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), out/'model_best.pth')
        torch.save(model.state_dict(), out/'model_epoch_last.pth.tmp')
        os.replace(out/'model_epoch_last.pth.tmp', out/'model_epoch_last.pth')
        state = {'config': config, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'epoch': epoch, 'best_acc': best_acc, 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all(), 'python_rng': npr.random.getstate(),
                 'numpy_rng': npr.np.random.get_state()}
        torch.save(state, str(state_path)+'.tmp')
        os.replace(str(state_path)+'.tmp', state_path)
        print(message, flush=True)
    (out/'done.json').write_text(json.dumps(config)+'\n')


if __name__ == '__main__':
    main()
