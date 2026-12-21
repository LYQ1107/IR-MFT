"""Offline, matched Dev candidate accounting. Never feeds labels to inference."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT/'configs/perceptual_mft_20261122.json').read_text())
PROTO = json.loads((ROOT/PLAN['protocol']).read_text())
WORK = Path(PLAN['work_root'])
DATA = Path(PLAN['data_root'])/'train'
OUT = Path('/var/tmp/liuyeqiang_mft_four_gpu_v1')
MODELS = ['CG3_source_RGB', 'FT_ir_110_s0_e72_raw', 'FT_ir_111_s0_e72_raw',
          'FT_ir_101_s0_e72_raw', 'FT_gray_111_s0_e72_raw', 'FT_rgb_111_s0_e72_raw',
          'FT_ir_111_s0_e72_IR_image_spatial_roll_raw', 'NP_temporal_ir_e06']


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def iou(a,b):
    inter = np.maximum(0, np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])).prod(2)
    area = lambda x: (x[:,2:]-x[:,:2]).prod(1)
    return inter / np.maximum(1e-9,area(a)[:,None]+area(b)-inter)


def annotations(seq):
    if seq not in PROTO['dev']+PROTO['train']:
        raise ValueError('Train and Dev only')
    path = Path(PLAN['evaluation']['GT_root'])/'train'/seq/'gt/gt.txt'
    assert digest(path)==PROTO['derived_gt_sha256']['train/'+seq]
    gt = np.loadtxt(path,delimiter=',')
    assert (gt[:,6]==1).all() and np.isin(gt[:,7],[1,8]).all()
    gt[:,4:6] += gt[:,2:4]
    return gt


def keep_candidates(frame,labels):
    keep = np.ones(len(frame),bool)
    if np.any(labels[:,7]==8):
        weights = iou(labels[:,2:6],frame[:,:4])
        weights[weights<.5-np.finfo(float).eps] = 0
        a,b = linear_sum_assignment(-weights)
        keep[b[(labels[a,7]==8)&(weights[a,b]>0)]] = False
    return keep


def measure(boxes,scores,gt):
    hits = iou(boxes,gt) >= .5
    low = (scores > np.float32(.1)) & (scores < np.float32(.7))
    high = scores >= np.float32(.7)
    def matched(mask):
        sub = hits[mask]
        return int(sub[linear_sum_assignment(sub.astype(int),maximize=True)].sum())
    tp = matched(low)
    background = int((~hits[low].any(1)).sum())
    return Counter(frames=1,gt=len(gt),low=int(low.sum()),matched=tp,
                   unmatched=background,duplicates=int(low.sum())-background-tp,
                   high=matched(high),additional=matched(low|high)-matched(high))


def coverage(frame,gt):
    # Diagnostic only. Multiple GT may overlap the same box.
    mask = frame[:,4] > np.float32(.1)
    return (iou(frame[mask,:4],gt)>=.5).any(0)


def load(seq,name):
    assert seq in PROTO['dev']
    if name.startswith('NP_'):
        base = WORK/'tracklet_permanence_20261127_r2/cache/dev'
        meta = json.loads((base/(seq+'.json')).read_text())
        info = meta
    else:
        base = WORK/'full_train_observations/structural_relative_predictions/dev'/seq
        meta = json.loads((base/'complete.json').read_text())
        info = meta['outputs'][name]
    assert not meta['GT_read'] and not meta['future_frame_input']
    path = Path(info['path'])
    assert digest(path) == info['sha256']
    with np.load(path) as z:
        offsets = z['offsets']
        assert np.array_equal(z['frame_ids'],np.arange(1,len(offsets)))
        det = z['detections'] if name.startswith('NP_') else np.column_stack((z['boxes'],z['scores']))
        assert offsets[-1] == len(det)
    return offsets,det,info['sha256']


def run(prefix=0):
    cv2.setNumThreads(1)
    result = {}
    for seq in PROTO['dev']:
        sources = {name:load(seq,name) for name in MODELS}
        gt = annotations(seq)
        totals = {name:defaultdict(Counter) for name in sources}
        n = int(gt[:,0].max())
        assert all(len(row[0])==n+1 for row in sources.values())
        for f in range(1,(prefix or n)+1):
            labels = gt[gt[:,0]==f]
            boxes = labels[labels[:,7]==1,2:6]
            gray = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'),cv2.IMREAD_REDUCED_GRAYSCALE_4)
            assert gray is not None
            strata = ['all','low_rms' if gray.std()<32 else 'normal_rms']
            if np.any(np.triu(iou(boxes,boxes),1)>.1):
                strata.append('overlap')
            base = None
            for name,(offsets,det,_) in sources.items():
                frame = det[offsets[f-1]:offsets[f]]
                frame = frame[keep_candidates(frame,labels)]
                row = measure(frame[:,:4],frame[:,4],boxes)
                seen = coverage(frame,boxes)
                if base is None:
                    assert name == 'CG3_source_RGB'
                    base = seen
                row.update(gained=int((seen & ~base).sum()), lost=int((base & ~seen).sum()))
                for group in strata:
                    totals[name][group].update(row)
        result[seq] = dict(counts=totals, hashes={k:v[2] for k,v in sources.items()})
        print(seq,flush=True)
    if not prefix:
        assert sum(v['counts'][MODELS[0]]['all']['frames'] for v in result.values())==4834
    with (OUT/('paired_prefix_v2.json' if prefix else 'paired_dev_v2.json')).open('x') as f:
        json.dump(result,f,indent=2)


if __name__ == '__main__':
    import sys
    run(8 if '--prefix' in sys.argv else 0)
