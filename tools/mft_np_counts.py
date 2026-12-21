"""Compare fresh, same-run NP controls using the V2 offline label policy."""
from collections import Counter,defaultdict
import json
import sys

import cv2
import numpy as np

from tools.mft_low_score_diagnosis import OUT,DATA,PROTO,measure,digest,iou,annotations,keep_candidates


def evaluate(seq,prefix):
    base = OUT/('np_controls_prefix' if prefix else 'np_controls')/seq
    record = json.loads((base/'complete.json').read_text())
    assert not record['GT_read'] and not record['future_frame_input']
    frames = record['first']+np.arange(record['frames'])
    data = {}
    for name,sha in record['hashes'].items():
        path = base/(name+'.npz')
        assert digest(path)==sha
        with np.load(path) as z:
            np.testing.assert_array_equal(z['frame_ids'],frames)
            data[name] = z['detections'],z['offsets']
    assert len(data)==3
    gt = annotations(seq)
    gt = gt[gt[:,0].argsort()]
    loc = gt[:,0].searchsorted(np.r_[frames,frames[-1]+1])
    totals = {k:defaultdict(Counter) for k in data}
    for j,f in enumerate(frames):
        labels = gt[loc[j]:loc[j+1]]
        boxes = labels[labels[:,7]==1,2:6]
        gray = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'),cv2.IMREAD_REDUCED_GRAYSCALE_4)
        groups = ['all','low_rms' if gray.std()<32 else 'normal_rms']
        if np.any(np.triu(iou(boxes,boxes),1)>.1):
            groups.append('overlap')
        for name,(d,idx) in data.items():
            frame = d[idx[j]:idx[j+1]]
            frame = frame[keep_candidates(frame,labels)]
            row = measure(frame[:,:4],frame[:,4],boxes)
            for group in groups:
                totals[name][group].update(row)
    print(seq,len(frames),flush=True)
    return dict(counts=totals,source=record)


if __name__=='__main__':
    cv2.setNumThreads(1)
    split = sys.argv[1]
    assert split in ('train','dev')
    prefix = '--prefix' in sys.argv
    result = {seq:evaluate(seq,prefix) for seq in PROTO[split]}
    with (OUT/('np_'+split+('_prefix' if prefix else '')+'_counts.json')).open('x') as stream:
        json.dump(result,stream,indent=2)
