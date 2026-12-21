"""Causal assembly. No evaluation labels are read in this process."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.mft_fish_dev import models,modalities,crop
from tools.mft_fish_tracker import FishTracker,normalize
from tools.mft_temporal_support import TemporalSupport
from tools.mft_low_score_diagnosis import OUT,ROOT,PLAN,PROTO,DATA,digest
from tools.eval_mft26ir import write_sequence_results

SPEC = ROOT/'configs/mft_final_diagnostic.json'
CASES = json.loads(SPEC.read_text())['cases']
FOLDER = OUT/'matrix'
NAMES = dict(source='CG3_source_RGB',uncertainty='uncertainty_only_ir_110_s0')
for key in ['ir','rgb','gray','roll','missing']:
    cue = key if key in ['ir','rgb','gray'] else 'ir'
    suffix = {'roll':'_IR_image_spatial_roll','missing':'_unavailable'}.get(key,'')
    NAMES[key] = f'local_{cue}_110_s0'+suffix
    NAMES['sc_'+key] = f'FT_{cue}_110_s0_e72_raw'+suffix


def authorized(split,seq):
    if split=='test':
        proof = json.loads((FOLDER/'freeze.json').read_text())
        assert seq in PROTO['historical_test'] and proof['selection']=='diagnostic_only'
        for path,sha in proof['sources'].items():
            assert digest(ROOT/path)==sha
        for path,sha in proof['weights'].items():
            assert digest(Path(path))==sha
    elif split not in ['train','dev'] or seq not in PROTO[split]:
        raise ValueError('Sequence outside protocol')


def check_gpu():
    devices = json.loads((OUT/'control_prefix_result.json').read_text())['devices']
    index = os.environ['CUDA_VISIBLE_DEVICES']
    assert index in devices and torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==devices[index].removeprefix('GPU-')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False


def votes(d,ref,view):
    # On identical decoded coordinates only. Absent evidence gives no vote.
    teacher = {tuple(r[:4]):r[4] for r in ref}
    other = {tuple(r[:4]):r[4] for r in view}
    return np.array([other.get(tuple(b[:4]),0.)>teacher.get(tuple(b[:4]),1.) for b in d],bool)


class Combined:
    def __init__(self,case):
        self.detector,self.cue,self.appearance,soc,ich = case
        self.stream = TemporalSupport(['ir' if self.cue else 'base'])
        self.publisher = next(iter(self.stream.publishers.values()))
        self.publisher.case.update(explain=soc,handoff=ich)
        self.memory = FishTracker()
        self.memory.reset('unused')
        if self.appearance:
            self.stream.core.association_hook = self.memory.adjust

    def step(self,seq,f,packet,features):
        d = packet[self.detector]
        z = features.get((self.detector,self.appearance))
        self.memory.embedding = z
        hits = votes(d,packet['source'],packet[self.cue]) if self.cue else np.zeros(len(d),bool)
        values = self.stream.update(seq,f,d,{},positive={'ir':hits})
        if z is not None:
            active = self.stream.core
            templates = self.memory.templates
            for t in active.tracked_stracks:
                if not t.is_activated or t.measurement_frame!=f:
                    continue
                prev = templates.get(t.track_id)
                current = z[t.proposal_index]
                if prev is None:
                    templates[t.track_id] = f,current.copy()
                elif t.score>=.6 and prev[1]@current>=.5:
                    templates[t.track_id] = f,normalize(.8*prev[1]+.2*current)
            keep = {t.track_id for t in active.tracked_stracks+active.lost_stracks}
            self.memory.templates = {k:v for k,v in templates.items() if k in keep}
        return next(iter(values.values()))


@torch.inference_mode()
def embeddings(nets,bgr,ir,packet):
    result = {}
    rolled = np.roll(ir,(ir.shape[0]//4,ir.shape[1]//4),(0,1))
    for detector,_,mode,_,_ in CASES.values():
        if not mode or (detector,mode) in result:
            continue
        boxes = packet[detector][:,:4]
        if not len(boxes):
            result[detector,mode] = np.empty((0,96),np.float32)
            continue
        image = rolled if mode=='roll' else ir if mode=='ir' else None
        x = torch.from_numpy(crop(bgr,image,boxes)).cuda().permute(0,3,1,2).float()/255
        branch = mode if mode in ['rgb','gray'] else 'ir'
        inputs = modalities(x,'missing' if mode=='masked' else branch)
        result[detector,mode] = nets[branch](*inputs)[0].cpu().numpy()
    return result


def packets(split,seq,prefix):
    if split=='test':
        from tools.mft_final_test_frames import produce
        yield from produce(seq,prefix)
        return
    data = {}
    timeline = None
    for key,name in NAMES.items():
        folder = (OUT if key.startswith('sc_') or key=='source' else OUT/'local')/'interaction_predictions'/split/seq
        meta = json.loads((folder/'complete.json').read_text())
        assert not meta['GT_read'] and not meta['future_frame_input']
        path = folder/(name+'.npz')
        assert digest(path)==meta['outputs'][name]['sha256']
        with np.load(path) as z:
            if timeline is None:
                timeline = z['frame_ids']
            np.testing.assert_array_equal(z['frame_ids'],timeline)
            data[key] = z['offsets'],z['detections']
    for j,f in enumerate(timeline[:8] if prefix else timeline):
        bgr = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'))
        ir = cv2.imread(str(Path(PLAN['generated_ir_root'])/split/seq/'infrared_diffv2ir'/f'{f:06d}.png'),-1)
        yield bgr,ir,{k:d[idx[j]:idx[j+1]] for k,(idx,d) in data.items()}


def process(split,seq,prefix):
    authorized(split,seq)
    check_gpu()
    out = FOLDER/(split+('_prefix' if prefix else ''))
    out.mkdir(exist_ok=True,parents=True)
    record = out/(seq+'.json')
    assert not record.exists()
    if not prefix:
        proof = json.loads((FOLDER/(split+'_prefix')/(seq+'.json')).read_text())
        assert proof['frames']==8 and proof['config']==digest(SPEC)
    nets = {k:v.cuda() for k,v in models().items()}
    engines = {k:Combined(case) for k,case in CASES.items()}
    rows = {k:[] for k in CASES}
    for f,(bgr,ir,packet) in enumerate(packets(split,seq,prefix),1):
        for name in ('missing','sc_missing'):
            np.testing.assert_array_equal(packet['source'],packet[name])
        features = embeddings(nets,bgr,ir,packet)
        for key,engine in engines.items():
            rows[key].extend(engine.step(seq,f,packet,features))
        if f%200==0:
            print(seq,f,flush=True)
    hashes = {}
    for name,values in rows.items():
        path = out/name/'track_results'/(seq+'.txt')
        write_sequence_results(str(path),values)
        hashes[name] = digest(path)
    assert hashes['Full_missing']==hashes['M1_missing']==hashes['SC_missing']==hashes['RGB']
    if not prefix and split!='test':
        for name,case in [('M1','ir_base'),('minus_M3','ir_paired'),('M1_RGB','rgb_base')]:
            old = OUT/'local'/('joint_'+split)/case/'track_results'/(seq+'.txt')
            assert hashes[name]==digest(old)
    record.write_text(json.dumps(dict(frames=f,config=digest(SPEC),hashes=hashes,
        inference_GT=False,future=False,gpu=os.environ['CUDA_VISIBLE_DEVICES']),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split',choices=['train','dev','test'])
    parser.add_argument('seq')
    parser.add_argument('--prefix',action='store_true')
    args = parser.parse_args()
    process(args.split,args.seq,args.prefix)
