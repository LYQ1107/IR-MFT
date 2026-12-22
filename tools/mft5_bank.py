"""Label-free S+C detections and shared per-frame RGB descriptors."""
import configparser
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import torch
import numpy as np
from tools.mft_low_score_diagnosis import PLAN,PROTO,ROOT,WORK,OUT,DATA,digest
from tools.mft_interaction_inference import context,load_bundle,specification,prepare,predict
from tools.extract_perceptual_mft_features import AppearanceEncoder,letterbox_tensor_array
from tools.mft_fish_crops import crop
from yolox.models.mft_fish_identity import FishIdentity

G = WORK/'mft_gpu5_final'
DOC = ROOT/'docs/fusion_research/mft_gpu5_final'
PRIOR = DOC.parent/'mft_four_gpu_v1/matrix_dev/freeze.json'
ARCH = WORK/'archive_reasoning_20261127/private_models.json'
SPEED = WORK/'tracklet_permanence_20261127_r2/Train_thresholds.json'
REID = ROOT.parent/'IR-MFT_assets/cfp/phase1/reid_rgb_seed0/epoch12.pt'
GPU = 'GPU-f07a0798-7ddc-ec7c-a27c-d47124bbfe81'
IR = 'FT_ir_110_s0_e72_raw'
NAMES = dict(base='CG3_source_RGB',ir=IR,rgb=IR.replace('_ir_', '_rgb_'),
             gray=IR.replace('_ir_', '_gray_'),roll=IR+'_IR_image_spatial_roll',missing=IR+'_unavailable')


def gpu():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5' and torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==GPU[4:]
    print('physical 5',GPU,flush=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False


def check():
    freeze=json.loads((DOC/'freeze.json').read_text())
    for file,sha in freeze['artifacts'].items():
        assert digest(ROOT/file)==sha,file
    return freeze


def encoders(modes):
    nets={}
    if 'archive' in modes:
        net=AppearanceEncoder()
        net.load_state_dict(torch.load(REID,map_location='cpu',weights_only=False)['model'])
        nets['archive']=net.cuda().half().eval()
    if 'fish' in modes:
        net=FishIdentity()
        state=torch.load(OUT/'fish_rgb.pt',map_location='cpu',weights_only=True)
        assert state['mode']=='rgb'
        net.load_state_dict(state['state'])
        nets['fish']=net.appearance.cuda().eval()
    return nets


@torch.inference_mode()
def encode(img,boxes,nets):
    result={}
    for name,net in nets.items():
        if not len(boxes):
            result[name]=np.empty((0,512 if name=='archive' else 96),np.float16)
            continue
        if name=='archive':
            x=np.stack([letterbox_tensor_array(img,b) for b in boxes])
            z=torch.cat([net(a.cuda().half()) for a in torch.from_numpy(x).split(64)])
        else:
            x=torch.from_numpy(crop(img,None,boxes)).cuda().permute(0,3,1,2).float()/255
            z=torch.nn.functional.normalize(net((x-.5)*2))
        result[name]=z.cpu().numpy().astype(np.float16)
        assert np.isfinite(result[name]).all()
    return result


def detector(names):
    spec=dict(models=[m for m in specification()['models'] if m['id'] in names.values()])
    assert len(spec['models'])==len(names)
    ctx=context()
    teacher,adapters,_,_=load_bundle(spec,*ctx[:5])
    stats=json.loads((WORK/'correlation_cache/calibration.json').read_text())['statistics']
    return teacher,adapters,spec,ctx[3],stats


def fresh(seq,split,frames,names,net):
    teacher,adapters,spec,c,stats=net
    root=Path(PLAN['data_root'])/'test' if split=='test' else DATA
    def one(f):
        return prepare(seq,split,[f],c['inference_input_hw'],stats,data=root)[0]
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(frames),4):
            fs=frames[start:start+4]
            batch=list(pool.map(one,fs))
            values=predict(batch,teacher,adapters,spec,c['architecture']['semantic_logit_bound'])
            for j,f in enumerate(fs):
                yield f,{k:values[name][j] for k,name in names.items()}


def inputs(seq,split,names,net,prefix):
    if split=='test':
        ini=configparser.ConfigParser()
        ini.read(Path(PLAN['data_root'])/'test'/seq/'seqinfo.ini')
        n=int(ini['Sequence']['seqLength'])
        yield from fresh(seq,split,range(1,9 if prefix else n+1),names,net)
        return
    folder=OUT/'interaction_predictions'/split/seq
    meta=json.loads((folder/'complete.json').read_text())
    assert not meta['GT_read'] and not meta['future_frame_input']
    first=meta['first']
    end=first+meta['frames']
    if split=='train':
        start=(end-1)*3//4+1
        yield from fresh(seq,split,range(start,min(first,start+8) if prefix else first),names,net)
        if prefix:return
    data={}
    for key,name in names.items():
        path=folder/(name+'.npz')
        assert digest(path)==meta['outputs'][name]['sha256']
        with np.load(path) as z:
            np.testing.assert_array_equal(z['frame_ids'],np.arange(first,end))
            data[key]=z['offsets'],z['detections']
    for i,f in enumerate(range(first,first+8 if prefix else end)):
        yield f,{k:d[idx[i]:idx[i+1]] for k,(idx,d) in data.items()}


def build(seq,split,names,nets,net,prefix):
    folder=G/('prefix' if prefix else 'bank')/split
    folder.mkdir(exist_ok=True,parents=True)
    meta=folder/(seq+'.json')
    path=folder/(seq+'.npz')
    if meta.exists():
        assert digest(path)==json.loads(meta.read_text())['sha']
        return
    root=Path(PLAN['data_root'])/'test' if split=='test' else DATA
    rows={k:[] for k in names}
    vectors={k:[] for k in nets}
    frames=[]
    for f,packet in inputs(seq,split,names,net,prefix):
        frames.append(f)
        if 'missing' in packet:
            np.testing.assert_array_equal(packet['base'],packet['missing'])
        boxes,idx=np.unique(np.concatenate([d[:,:4] for d in packet.values()]),axis=0,return_inverse=True)
        image=cv2.imread(str(root/seq/'visible'/f'{f:06d}.jpg'))
        for mode,z in encode(image,boxes,nets).items():
            vectors[mode].append(z)
        start=0
        for k,d in packet.items():
            rows[k].append(np.column_stack((d,idx.ravel()[start:start+len(d)])).astype(np.float32))
            start+=len(d)
        if len(frames)%250==0:print(seq,len(frames),flush=True)
    arrays=dict(frames=np.array(frames))
    for k,values in {**vectors,**rows}.items():
        arrays[k]=np.concatenate(values)
        arrays[k+'_idx']=np.r_[0,np.cumsum(list(map(len,values)))]
    if not prefix:
        with np.load(G/'prefix'/split/path.name) as prev:
            for k,a in arrays.items():
                np.testing.assert_array_equal(prev[k],a[:len(prev[k])])
    np.savez(path,**arrays)
    record=dict(gpu=5,uuid=GPU,sha=digest(path),frames=len(frames),first=frames[0],last=frames[-1],
                names=names,encoders=list(nets),gt=False)
    print(seq,record,flush=True)
    meta.write_text(json.dumps(record,indent=2))


def main(split):
    assert split in ('train','dev','test')
    gpu()
    previous=json.loads(PRIOR.read_text())
    for path,sha in previous['weights'].items():
        if 'local/' not in path and ('110_s0' in path or path.endswith('fish_rgb.pt')):
            assert digest(Path(path))==sha
    names=NAMES if split!='train' else {k:NAMES[k] for k in ('base','ir')}
    modes=[check()['selected']['encoder']] if split=='test' else ['archive','fish']
    nets=encoders(modes)
    net=None if split=='dev' else detector(names)
    for prefix in (True,False):
        for seq in PROTO['historical_test' if split=='test' else split]:
            build(seq,split,names,nets,net,prefix)


if __name__=='__main__':
    for split in sys.argv[1:]:main(split)
