"""Offline low-score localization probe on shared RGB proposals."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata

from tools.mft_contour_support import views
from tools.mft_low_score_diagnosis import load, PLAN, DATA, OUT, PROTO, digest, iou, annotations, keep_candidates


def collect(seq, prefix):
    assert seq in PROTO['dev']
    offsets,det,sha = load(seq,'CG3_source_RGB')
    n = 8 if prefix else len(offsets)-1
    packets = []
    for f in range(1,n+1):
        d = det[offsets[f-1]:offsets[f]]
        low = d[(d[:,4]>.1)&(d[:,4]<.7)]
        bgr = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'))
        path = Path(PLAN['generated_ir_root'])/'dev'/seq/'infrared_diffv2ir'/f'{f:06d}.png'
        ir = cv2.imread(str(path),-1)
        assert ir is not None
        scores = views(bgr,ir,low[:,:4])
        np.testing.assert_array_equal(scores['missing'],scores['rgb'])
        packets.append((low,d[d[:,4]>=.7],scores))
    return packets,sha


def evaluate(seq,packets):
    gt = annotations(seq)
    valid = []
    positives = []
    for f,(low,high,_) in enumerate(packets,1):
        labels = gt[gt[:,0]==f]
        boxes = labels[labels[:,7]==1,2:6]
        keep = keep_candidates(np.vstack([high,low]),labels)
        valid.append(keep[len(high):])
        low = low[valid[-1]]
        high = high[keep[:len(high)]]
        missed = ~(iou(high[:,:4],boxes)>=.5).any(0)
        positives.append((iou(low[:,:4],boxes[missed])>=.5).any(1))
    y = np.concatenate(positives)
    count = int(y.sum())
    outputs = dict(n=len(y),positive=count,auc={})
    if count and count<len(y):
        for k in packets[0][2]:
            x = np.concatenate([p[2][k] for p in packets])[np.concatenate(valid)]
            outputs['auc'][k] = float((rankdata(x)[y].sum()-count*(count+1)/2)/(count*(len(y)-count)))
    return outputs


if __name__=='__main__':
    cv2.setNumThreads(1)
    prefix = '--prefix' in sys.argv
    rows = {}
    for seq in PROTO['dev']:
        packets,sha = collect(seq,prefix)
        rows[seq] = dict(frames=len(packets),sha256=sha,**evaluate(seq,packets))
        print(seq,rows[seq],flush=True)
    with (OUT/('contour_prefix_v2.json' if prefix else 'contour_dev_v2.json')).open('x') as f:
        json.dump(rows,f,indent=2)
