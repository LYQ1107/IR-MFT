"""Bounded supervised Train-only cache for new fish identity encoders."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from tools.mft_low_score_diagnosis import ROOT, PLAN, DATA, OUT, WORK, PROTO, digest

CONFIG = ROOT/'configs/mft_fish_crop_v1.json'
C = json.loads(CONFIG.read_text())


def crop(bgr,ir,boxes):
    # Shared coordinates for training boxes and online detections.
    if ir is not None and (ir.shape!=bgr.shape[:2] or ir.dtype!=np.uint8):
        raise ValueError('Require aligned scalar IR')
    boxes = np.asarray(boxes,dtype=np.float32).reshape(-1,4)
    h,w = C['height'],C['width']
    if len(boxes)==0:
        return np.empty((0,h,w,3+int(ir is not None)),np.uint8)
    sizes = boxes[:,2:]-boxes[:,:2]
    if not (sizes>0).all():
        raise ValueError('Expected positive xyxy extents')
    def coords(j,n):
        ticks = ((np.arange(n,dtype=np.float32)+.5)/n-.5)*(1+2*C['padding'])
        return boxes[:,j,None]+sizes[:,j,None]*(.5+ticks)
    x,y = np.broadcast_arrays(coords(0,w)[:,None,:],coords(1,h)[:,:,None])
    def sample(image):
        return cv2.remap(image,x.reshape(-1,w),y.reshape(-1,w),cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).reshape(len(boxes),h,w,-1)
    rgb = sample(bgr)[...,::-1]
    return np.ascontiguousarray(rgb) if ir is None else np.concatenate([rgb,sample(ir)],axis=-1)


def prepare(seq,smoke):
    if seq not in PROTO['train']:
        raise ValueError('Training sequences only')
    n = json.loads((WORK/'structural_full_train_schedule/complete.json').read_text())['lengths'][seq]
    label = DATA/seq/'gt/gt.txt'
    assert digest(label)==PROTO['gt_hashes'][seq]
    gt = np.loadtxt(label,delimiter=',')
    stop = int(n*C['train_fraction'])
    gt = gt[(gt[:,0]<=stop)&((gt[:,0]-1)%C['stride']==0)]
    gt = gt[np.lexsort((gt[:,1],gt[:,0]))]
    if smoke:
        gt = gt[gt[:,0]<=1+C['stride']]
    assert (gt[:,6:]==1).all() and len(gt)>0
    gt[:,4:6] += gt[:,2:4]
    frames,starts = np.unique(gt[:,0].astype(int),return_index=True)
    out = OUT/('crop_prefix' if smoke else 'crop_train')
    out.mkdir(exist_ok=True)
    path = out/f'{seq}.npy'
    assert not path.exists()
    data = np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,
                                    shape=(len(gt),C['height'],C['width'],4))
    for f,a,b in zip(frames,starts,np.r_[starts[1:],len(gt)]):
        rgb = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'))
        ir = cv2.imread(str(Path(PLAN['generated_ir_root'])/'train'/seq/'infrared_diffv2ir'/f'{f:06d}.png'),-1)
        assert rgb is not None and ir is not None
        data[a:b] = crop(rgb,ir,gt[a:b,2:6])
    data.flush()
    index = path.with_suffix('.npz')
    np.savez(index,frame=gt[:,0].astype(int),identity=gt[:,1].astype(int))
    proof = dict(sequence=seq,frames=len(frames),last=int(frames[-1]),stop=stop,crops=len(gt),
                 config_sha256=digest(CONFIG),data_sha256=digest(path),index_sha256=digest(index))
    path.with_suffix('.json').write_text(json.dumps(proof,indent=2))
    print(seq,len(frames),len(gt),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    for sequence in PROTO['train']:
        prepare(sequence,'--prefix' in sys.argv)
