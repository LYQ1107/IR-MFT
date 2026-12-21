"""Evaluate temporal shadow admission and conflict resolution on frozen RGB detections."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.eval_mft26ir import run_trackeval,write_sequence_results
from tools.mft_fish_crops import crop,CONFIG
from tools.mft_fish_tracker import FishTracker
from tools.mft_low_score_diagnosis import ROOT,DATA,PLAN,PROTO,OUT,digest
from yolox.models.mft_fish_identity import FishIdentity,modalities

SPEC = json.loads((ROOT/'configs/mft_fish_tracker_dev_v1.json').read_text())


def models():
    result = {}
    for mode in ['rgb','gray','ir']:
        packet = torch.load(OUT/f'fish_{mode}.pt',map_location='cpu',weights_only=True)
        assert packet['mode']==mode and packet['config']==digest(CONFIG)
        result[mode] = FishIdentity().eval()
        result[mode].load_state_dict(packet['state'])
    return result


@torch.inference_mode()
def encode(nets,bgr,ir,boxes):
    def tensor(image):
        return torch.from_numpy(crop(bgr,image,boxes)).permute(0,3,1,2).float()/255
    if len(boxes)==0:
        return {k:np.empty((0,96),np.float32) for k in SPEC['controls']}
    current = tensor(ir)
    rgb = tensor(None)
    values = {}
    for key in ['rgb','gray']:
        values[key] = nets[key](*modalities(rgb,key))[0].numpy()
    if ir is None:
        return dict(missing=values['rgb'])
    shifted = np.roll(ir,(ir.shape[0]//4,ir.shape[1]//4),(0,1))
    values['ir'] = nets['ir'](*modalities(current,'ir'))[0].numpy()
    values['roll'] = nets['ir'](*modalities(tensor(shifted),'ir'))[0].numpy()
    values['masked'] = nets['ir'](*modalities(rgb,'missing'))[0].numpy()
    values['missing'] = values['rgb'].copy()
    return values


def trackers():
    return {(mode,case):FishTracker(peripheral=p,association=a,soc=soc,ich=ich,
                weight=SPEC['weight'],coherence=SPEC['coherence'])
            for mode in SPEC['controls'] for case,(p,a,soc,ich) in SPEC['cases'].items()
            if (mode=='ir' or case not in ['without_SOC','without_ICH'])
            and (mode=='rgb' or case!='base')}


def process(nets,seq,split,prefix,out):
    if split not in ['train','dev'] or seq not in PROTO[split]:
        raise ValueError('Train/Dev only')
    folder = OUT/'interaction_predictions'/split/seq
    record = json.loads((folder/'complete.json').read_text())
    assert not record['GT_read'] and not record['future_frame_input']
    path = folder/(SPEC['source']+'.npz')
    assert digest(path)==record['outputs'][SPEC['source']]['sha256']
    with np.load(path) as z:
        offsets,dets,frames = z['offsets'],z['detections'],z['frame_ids']
    assert np.array_equal(frames,np.arange(record['first'],record['first']+record['frames']))
    engines = trackers()
    tracks = {k:[] for k in engines}
    for j,f in enumerate(frames[:8] if prefix else frames):
        bgr = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'))
        ir = cv2.imread(str(Path(PLAN['generated_ir_root'])/split/seq/'infrared_diffv2ir'/f'{f:06d}.png'),-1)
        assert bgr is not None and ir is not None
        d = dets[offsets[j]:offsets[j+1]]
        features = encode(nets,bgr,ir,d[:,:4])
        if prefix:
            np.testing.assert_array_equal(features['missing'],encode(nets,bgr,None,d[:,:4])['missing'])
        for key,engine in engines.items():
            tracks[key].extend(engine.update(seq,j+1,d,features[key[0]]))
    summary = {}
    for (mode,case),rows in tracks.items():
        name = mode+'_'+case
        path = out/name/'track_results'/(seq+'.txt')
        write_sequence_results(str(path),rows)
        engine = engines[mode,case]
        summary[name] = dict(sha256=digest(path),rows=len(rows),adjusted_edges=engine.changes,
                             **engine.publisher.statistics)
    for case in ['peripheral','association','both']:
        assert summary['missing_'+case]['sha256']==summary['rgb_'+case]['sha256']
    (out/(seq+'.json')).write_text(json.dumps(summary,indent=2))
    print(seq,'verified',flush=True)


def tail_reference(out):
    # Build evaluation-only reference after all tracker outputs have been closed.
    folder = out/'evaluation_only'
    for seq in PROTO['train']:
        meta = json.loads((OUT/'interaction_predictions/train'/seq/'complete.json').read_text())
        offset = meta['first']-1
        dst = folder/'train'/seq
        (dst/'gt').mkdir(parents=True,exist_ok=False)
        src = DATA/seq
        assert digest(src/'gt/gt.txt')==PROTO['gt_hashes'][seq]
        with (src/'gt/gt.txt').open() as f,(dst/'gt/gt.txt').open('x') as g:
            for line in f:
                head,tail = line.split(',',1)
                if int(head)>offset:
                    g.write(str(int(head)-offset)+','+tail)
        info = (src/'seqinfo.ini').read_text()
        length = meta['frames']
        assert f'seqLength={length+offset}' in info
        (dst/'seqinfo.ini').write_text(info.replace(f'seqLength={length+offset}',f'seqLength={length}'))
    return str(folder)


def run(split,prefix,resume=False):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    nets = models()
    out = OUT/('fish_tracker_'+split+('_prefix' if prefix else ''))
    out.mkdir(exist_ok=resume)
    for seq in PROTO[split]:
        audit = out/(seq+'.json')
        if resume and audit.exists():
            completed = json.loads(audit.read_text())
            assert set(completed)=={k+'_'+v for k,v in trackers()}
            for name,row in completed.items():
                assert digest(out/name/'track_results'/(seq+'.txt'))==row['sha256']
            print(seq,'restored',flush=True)
            continue
        process(nets,seq,split,prefix,out)
    if not prefix:
        e = PLAN['evaluation']
        gt_root = tail_reference(out) if split=='train' else e['GT_root']
        scores = {}
        for mode,case in trackers():
            name = mode+'_'+case
            p = out/name
            scores[name] = run_trackeval(str(p/'track_results'),gt_root,str(p),PROTO[split],
                                         e['TrackEval_root'],data_split='train')
        (out/'summary.json').write_text(json.dumps(scores,indent=2))


if __name__=='__main__':
    if '--resume-train' in sys.argv:
        run('train',False,True)
        sys.exit(0)
    for split in ['dev','train']:
        run(split,True)
    for split in ['dev','train']:
        run(split,False)
