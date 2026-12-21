"""Offline diagnostics on paired detector packets, including actual IR interventions."""
from collections import Counter,defaultdict
import json
import sys

import cv2
import numpy as np

from tools.mft_low_score_diagnosis import OUT,DATA,PROTO,WORK,measure,digest,iou,load,coverage,annotations,keep_candidates


def packets(split,seq,prefix):
    folder = OUT/('interaction_prefix' if prefix else 'interaction_predictions')/split/seq
    record = json.loads((folder/'complete.json').read_text())
    assert not record['GT_read'] and not record['future_frame_input']
    first = record['first']
    frames = np.arange(first,first+record['frames'])
    sources = {}
    for name,meta in record['outputs'].items():
        path = folder/(name+'.npz')
        assert digest(path)==meta['sha256']
        with np.load(path) as z:
            np.testing.assert_array_equal(z['frame_ids'],frames)
            sources[name] = z['offsets'],z['detections']
    for name,(idx,d) in sources.items():
        if name.endswith('_unavailable'):
            for a,b in zip((idx,d),sources['CG3_source_RGB']):
                np.testing.assert_array_equal(a,b)
    if split=='train':
        path = WORK/'candidate_train_bank_20261127/cache'/f'{seq}.npz'
        info = json.loads(path.with_suffix('.json').read_text())
        assert digest(path)==info['sha256'] and not info['GT_labels_parsed'] and not info['future_frame_input']
        with np.load(path) as z:
            offsets,dets = z['offsets'],z['detections']
            np.testing.assert_array_equal(z['frame_ids'][frames-1],frames)
    else:
        offsets,dets,_ = load(seq,'NP_temporal_ir_e06')
    offsets = offsets[first-1:frames[-1]+1]
    sources['NP_temporal_ir_e06'] = offsets-offsets[0],dets[offsets[0]:offsets[-1]]
    return frames,sources


def summarize(split,seq,prefix):
    frames,sources = packets(split,seq,prefix)
    gt = annotations(seq)
    gt = gt[gt[:,0].argsort()]
    loc = gt[:,0].searchsorted(np.r_[frames,frames[-1]+1])
    totals = {name:defaultdict(Counter) for name in sources}
    for j,f in enumerate(frames):
        labels = gt[loc[j]:loc[j+1]]
        gt_boxes = labels[labels[:,7]==1,2:6]
        gray = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'),cv2.IMREAD_REDUCED_GRAYSCALE_4)
        strata = ['all','low_rms' if gray.std()<32 else 'normal_rms']
        if np.any(np.triu(iou(gt_boxes,gt_boxes),1)>.1):
            strata.append('overlap')
        def frame(key):
            off,d = sources[key]
            data = d[off[j]:off[j+1]]
            return data[keep_candidates(data,labels)]
        base = coverage(frame('CG3_source_RGB'),gt_boxes)
        for name in sources:
            d = frame(name)
            seen = coverage(d,gt_boxes)
            row = measure(d[:,:4],d[:,4],gt_boxes)
            row.update(gained=int((seen & ~base).sum()),lost=int((base & ~seen).sum()))
            for group in strata:
                totals[name][group].update(row)
    print(seq,len(frames),flush=True)
    return totals


if __name__=='__main__':
    cv2.setNumThreads(1)
    prefix = '--prefix' in sys.argv
    out = {s:{seq:summarize(s,seq,prefix) for seq in PROTO[s]} for s in ['dev','train']}
    with (OUT/('counts_prefix_v2.json' if prefix else 'counts_full_v2.json')).open('x') as f:
        json.dump(out,f,indent=2)
