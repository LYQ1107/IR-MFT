"""In-sample diagnostic for the last fifth of each Train sequence, never validation."""
import json
from collections import Counter, defaultdict

import cv2
import numpy as np

from tools.mft_low_score_diagnosis import DATA, WORK, OUT, PROTO, digest, measure, iou


def run(prefix=False):
    cv2.setNumThreads(1)
    results = {}
    lengths = json.loads((WORK/'structural_full_train_schedule/complete.json').read_text())['lengths']
    for seq in PROTO['train']:
        path = WORK/'candidate_train_bank_20261127/cache'/f'{seq}.npz'
        meta = json.loads(path.with_suffix('.json').read_text())
        n = lengths[seq]
        assert meta['frames']==n and meta['split']=='train' and meta['sequence']==seq
        assert not any(meta[k] for k in ('future_frame_input','GT_labels_parsed','oracle_GT_crops_used'))
        assert digest(path)==meta['sha256']
        with np.load(path) as z:
            offsets, det = z['offsets'], z['detections']
            assert np.array_equal(z['frame_ids'],np.arange(1,n+1))
            assert offsets[-1]==len(det)
        labels = DATA/seq/'gt/gt.txt'
        assert digest(labels)==PROTO['gt_hashes'][seq]
        gt = np.loadtxt(labels,delimiter=',')
        assert (gt[:,6:]==1).all()
        gt[:,4:6] += gt[:,2:4]
        gt = gt[gt[:,0].argsort()]
        loc = gt[:,0].searchsorted(np.arange(1,n+2))
        start = n*4//5+1
        counts = defaultdict(Counter)
        for f in range(start,min(n+1,start+8) if prefix else n+1):
            frame = det[offsets[f-1]:offsets[f]]
            boxes = gt[loc[f-1]:loc[f],2:6]
            row = measure(frame[:,:4],frame[:,4],boxes)
            gray = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'),cv2.IMREAD_REDUCED_GRAYSCALE_4)
            counts['all'].update(row)
            counts['low_rms' if gray.std()<32 else 'normal_rms'].update(row)
            if np.any(np.triu(iou(boxes,boxes),1)>.1):
                counts['overlap'].update(row)
        results[seq] = dict(start=start,counts=counts,source_sha256=meta['sha256'])
        print(seq,counts['all'],flush=True)
    with (OUT/('np_tail_prefix.json' if prefix else 'np_tail.json')).open('x') as stream:
        json.dump(results,stream,indent=2)


if __name__=='__main__':
    run(True)
    run()
