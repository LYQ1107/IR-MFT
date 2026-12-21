"""Matched same-sequence retrieval. All fitting samples precede the held-out tail."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.mft_fish_crops import C,CONFIG,OUT,PROTO,digest
from yolox.models.mft_fish_identity import FishIdentity,modalities,retrieval_loss


def pairs(frames,ids):
    groups = {}
    for i,(f,identity) in enumerate(zip(frames,ids)):
        current = groups.setdefault(int(f),{})
        if identity in current:
            raise ValueError('Repeated frame identity')
        current[identity] = i
    output = []
    for f,current in groups.items():
        for delta in C['pair_gaps_in_samples']:
            prev = groups.get(f-delta*C['stride'],{})
            common = sorted(current.keys() & prev.keys())
            if len(common)>=2:
                output.append(np.array([[prev[k],current[k]] for k in common]))
    return output


def read(smoke):
    directory = OUT/('crop_prefix' if smoke else 'crop_train')
    data = {}
    for seq in PROTO['train']:
        path = directory/f'{seq}.npy'
        meta = json.loads(path.with_suffix('.json').read_text())
        assert meta['sequence']==seq and meta['config_sha256']==digest(CONFIG)
        assert digest(path)==meta['data_sha256'] and digest(path.with_suffix('.npz'))==meta['index_sha256']
        crops = np.load(path,mmap_mode='r')
        with np.load(path.with_suffix('.npz')) as z:
            frames,ids = z['frame'],z['identity']
        assert len(crops)==len(frames)==len(ids) and max(frames)<=meta['stop']
        choices = pairs(frames,ids)
        if not choices:
            raise ValueError('No paired observations for '+seq)
        data[seq] = crops,choices
    return data


def fit(mode,smoke=False,device='cpu'):
    torch.manual_seed(C['seed'])
    rng = np.random.default_rng(C['seed'])
    data = read(smoke)
    model = FishIdentity().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=C['lr'])
    records = []
    for epoch in range(1 if smoke else C['epochs']):
        losses = []
        # One simultaneous retrieval per sequence, balanced across sequence lengths.
        for _ in range(1 if smoke else 128):
            packets = []
            for seq,(crops,choices) in data.items():
                group = choices[rng.integers(len(choices))]
                group = group[rng.permutation(len(group))[:16]]
                packets.append(crops[group])
            sizes = [len(p) for p in packets]
            tensor = torch.from_numpy(np.concatenate(packets)).to(device).permute(1,0,4,2,3).float()/255
            # Partial occlusion applies in the same coordinates to every channel.
            for x in tensor[1]:
                if rng.random()<.5:
                    y,j = rng.integers([0,0],[33,41])
                    x[:,y:y+16,j:j+24] = .5
            prev,now = tensor
            a,_ = model(*modalities(prev,mode))
            b,_ = model(*modalities(now,mode))
            # Include RGB-only loss to keep the fallback discriminative.
            ra,_ = model(prev[:,:3])
            rb,_ = model(now[:,:3])
            def objective(x,y):
                return torch.stack([retrieval_loss(i,j,C['temperature'])
                                    for i,j in zip(x.split(sizes),y.split(sizes))]).mean()
            loss = objective(a,b)+.5*objective(ra,rb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        records.append(float(np.mean(losses)))
        print(mode,epoch+1,records[-1],flush=True)
    if not smoke:
        path = OUT/f'fish_{mode}.pt'
        with path.open('xb') as file:
            torch.save(dict(state=model.state_dict(),mode=mode,config=digest(CONFIG),history=records),file)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=C['controls'],required=True)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if args.smoke:
        fit(args.mode,True)
    else:
        import os
        mapping = json.loads((OUT/'fit_exit.json').read_text())
        assert not any(mapping['codes'].values())
        gpu = os.environ['CUDA_VISIBLE_DEVICES']
        assert gpu in mapping['mapping'].values() and torch.cuda.device_count()==1
        assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==mapping['idle_before'][gpu].removeprefix('GPU-')
        fit(args.mode,False,'cuda')
