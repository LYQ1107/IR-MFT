"""Fixed epoch-72 interaction extraction. Label-free, Train tail and Dev only."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.extract_structural_full_train import context, load_bundle
from tools.extract_structural_relative import (auxiliary_input, exact_half_preproc, structural_grid,
    head_predictions, detections, indexed_postprocess, decoded_relative_response, postprocess)
from tools.mft_low_score_diagnosis import ROOT, PROTO, OUT, WORK, DATA, PLAN, digest


def specification():
    controls = json.loads((ROOT/'configs/mft_four_gpu_interaction.json').read_text())
    rows = [dict(id='CG3_source_RGB',cue='rgb',baseline=True)]
    for cue in ['ir','rgb','gray']:
        for bits in ['101','110','111']:
            directory = OUT if [cue,bits] in controls['assignments'].values() else WORK/'structural_full_train_fit'
            path = directory/f'{cue}_{bits}_s0/epoch72.pt'
            row = dict(id=f'FT_{cue}_{bits}_s0_e72_raw',cue=cue,components=bits,
                       variant='no_centering' if bits=='101' else 'no_cycle',epoch=72,checkpoint=str(path))
            rows.append(row)
            if cue=='ir':
                for intervention in ('IR_image_spatial_roll','unavailable'):
                    rows.append(dict(row,id=row['id']+'_'+intervention,intervention=intervention))
    return dict(models=rows)


def local_specification():
    config = json.loads((ROOT/'configs/mft_local_contrast_v1.json').read_text())
    rows = [dict(id='CG3_source_RGB',cue='rgb',baseline=True)]
    for slot,(cue,bits) in config['assignments'].items():
        gate = config['variants'][slot]
        name = f'{gate}_{cue}_{bits}_s0'
        row = dict(id=name,cue=cue,components=bits,variant='no_cycle',local_gate=gate,
                   epoch=72,checkpoint=str(Path(config['external_root'])/name/'epoch72.pt'))
        rows.append(row)
        if cue=='ir':
            for intervention in ('IR_image_spatial_roll','unavailable'):
                rows.append(dict(row,id=name+'_'+intervention,intervention=intervention))
    return dict(models=rows)


def window(seq,split,prefix):
    if split not in ('train','dev') or seq not in PROTO[split]:
        raise ValueError('Train and Dev only')
    if split=='train':
        n = json.loads((WORK/'structural_full_train_schedule/complete.json').read_text())['lengths'][seq]
        first = n*4//5+1
    else:
        n = json.loads((WORK/'full_train_observations/structural_relative_predictions/dev'/seq/'complete.json').read_text())['frames']
        first = 1
    return range(first,min(n+1,first+8) if prefix else n+1)


def prepare(seq,split,frames,hw,stats,*,data=DATA):
    batch = []
    for frame in frames:
        rgb = cv2.imread(str(data/seq/'visible'/f'{frame:06d}.jpg'))
        ir = cv2.imread(str(Path(PLAN['generated_ir_root'])/split/seq/'infrared_diffv2ir'/f'{frame:06d}.png'),-1)
        assert ir is not None and ir.shape==rgb.shape[:2] and ir.dtype==np.uint8
        gray = cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
        images = dict(gray=gray,ir=ir,roll=np.roll(ir,(ir.shape[0]//4,ir.shape[1]//4),(0,1)))
        value,ratio = exact_half_preproc(rgb,hw,(.485,.456,.406),(.229,.224,.225))
        item = dict(rgb=value,ratio=ratio)
        for name,image in images.items():
            norm = stats['gray' if name=='gray' else 'ir']
            item[name] = auxiliary_input(image,hw,norm['mean'],norm['std'])[0]
            item[name+'_desc'],item[name+'_valid'] = structural_grid(image,hw)
            item[name+'_ok'] = bool(image.max()!=image.min())
        batch.append(item)
    return batch


@torch.inference_mode()
def predict(batch,model,loaded,spec,bound):
    def tensor(k):
        return torch.from_numpy(np.stack([b[k] for b in batch])).cuda()
    features = {k:model.backbone(tensor(k)) for k in ['rgb','ir','gray','roll']}
    teacher = model.head(features['rgb'])
    raw,_ = head_predictions(model.head,features['rgb'])
    scores = []
    offset = 0
    for x in features['rgb']:
        count = x.shape[2]*x.shape[3]
        level = teacher[:,offset:offset+count]
        scores.append((level[:,:,4]*level[:,:,5]).reshape(len(batch),1,*x.shape[-2:]))
        offset += count
    ratios = [b['ratio'] for b in batch]
    base = [detections(d,r) for d,r in zip(postprocess(teacher.clone(),1,.1,.7),ratios)]
    result = {'CG3_source_RGB':base}
    q,qv = tensor('gray_desc'),tensor('gray_valid')
    for row in spec['models'][1:]:
        name = row['id']
        intervention = row.get('intervention')
        view = 'roll' if intervention=='IR_image_spatial_roll' else row['cue']
        key = 'gray' if view=='rgb' else view
        ok = tensor(key+'_ok') if view!='rgb' else torch.ones(len(batch),dtype=torch.bool,device='cuda')
        if intervention=='unavailable':
            ok = torch.zeros_like(ok)
        args = (features['rgb'],features[view],scores,q,tensor(key+'_desc'),qv,tensor(key+'_valid'),ok)
        adapter = loaded[name]
        current = head_predictions(model.head,adapter(*args))[0]
        null = head_predictions(model.head,adapter(*args,null=True))[0]
        pred = decoded_relative_response(current,null,raw,teacher,centered=adapter.centered,bound=bound)
        assert torch.equal(pred[:,:,:4],teacher[:,:,:4])
        outputs,_ = indexed_postprocess(pred,1,.1,.7)
        det = [detections(d,r) for d,r in zip(outputs,ratios)]
        if intervention=='unavailable':
            for a,b in zip(det,base):
                np.testing.assert_array_equal(a,b)
        result[name] = det
    return result


def run(split,seq,prefix,local=False):
    folder = OUT/'local' if local else OUT
    if local:
        codes = json.loads((folder/'fit_exit.json').read_text())
        assert len(codes)==4 and not any(codes.values())
    frames = window(seq,split,prefix)
    output = folder/('interaction_prefix' if prefix else 'interaction_predictions')/split/seq
    if not prefix:
        check = json.loads((folder/'interaction_prefix'/split/seq/'complete.json').read_text())
        assert check['frames']==8 and check['code']==digest(Path(__file__))
    proof = json.loads((OUT/'fit_exit.json').read_text())
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    assert not any(proof['codes'].values()) and gpu in proof['mapping'].values()
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==proof['idle_before'][gpu].removeprefix('GPU-')
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.45,0)
    cv2.setNumThreads(1)
    plan,study,study_path,config,config_path,_ = context()
    spec = local_specification() if local else specification()
    model,loaded,info,_ = load_bundle(spec,plan,study,study_path,config,config_path)
    calibration = json.loads((WORK/'correlation_cache/calibration.json').read_text())
    assert calibration['config_sha256']==config['parent_plan_sha256']
    buffers = {k:[] for k in loaded}
    output.mkdir(parents=True,exist_ok=False)
    for i in range(0,len(frames),4):
        batch = prepare(seq,split,frames[i:i+4],config['inference_input_hw'],calibration['statistics'])
        rows = predict(batch,model,loaded,spec,config['architecture']['semantic_logit_bound'])
        for name,values in rows.items():
            buffers[name].extend(values)
    if split=='dev':
        historical = WORK/'full_train_observations/structural_relative_predictions/dev'/seq
        reference = json.loads((historical/'complete.json').read_text())['outputs']
        for name in sorted(set(reference)&set(buffers)):
            path = Path(reference[name]['path'])
            assert digest(path)==reference[name]['sha256']
            with np.load(path) as archive:
                end = archive['offsets'][len(frames)]
                np.testing.assert_array_equal(archive['offsets'][:len(frames)+1],
                                              np.r_[0,np.cumsum(list(map(len,buffers[name])))])
                np.testing.assert_array_equal(np.c_[archive['boxes'][:end],archive['scores'][:end]],
                                              np.concatenate(buffers[name]))
    outputs = {}
    for name,values in buffers.items():
        assert len(values)==len(frames)
        path = output/(name+'.npz')
        np.savez_compressed(path,frame_ids=np.array(frames),detections=np.concatenate(values),
                            offsets=np.r_[0,np.cumsum(list(map(len,values)))])
        outputs[name]=dict(sha256=digest(path),checkpoint=info[name].get('checkpoint_sha256'))
    meta = dict(sequence=seq,split=split,frames=len(frames),first=frames.start,outputs=outputs,
                code=digest(Path(__file__)),GT_read=False,future_frame_input=False,physical_gpu=gpu)
    (output/'complete.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split',choices=['dev','train'])
    parser.add_argument('sequence')
    parser.add_argument('--prefix',action='store_true')
    parser.add_argument('--local',action='store_true')
    args = parser.parse_args()
    run(args.split,args.sequence,args.prefix,args.local)
