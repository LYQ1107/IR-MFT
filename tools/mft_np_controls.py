"""Regenerate only the missing matched NP temporal e06 controls without reading GT."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.fusion_memory_model_loading import load_fusion_snapshot_cpu,load_source_rgb_cpu
from tools.native_pyramid_design import snapshot_row
from tools.native_pyramid_experiment import context,read
from tools.native_pyramid_online_inference import OnlineNativeDetector
from tools.mft_low_score_diagnosis import ROOT,OUT,DATA,digest


def run(sequences,prefix):
    plan,study,proto,calibration,work,checkpoint = context()
    index = os.environ['CUDA_VISIBLE_DEVICES']
    uuid = read(OUT/'control_prefix_result.json')['devices'][index]
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==uuid.removeprefix('GPU-')
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    teacher = load_source_rgb_cpu(checkpoint,study['source_RGB_sha256']).cuda().half().eval().requires_grad_(False)
    rows,modules = [],{}
    for cue in ['rgb','gray','ir']:
        fit = 'temporal_'+cue
        row = snapshot_row(work,fit,6)
        arm = read(ROOT/f'configs/perceptual_native_pyramid_fit_cases_20261124/{fit}.json')
        progress = read(work/f'native_pyramid_fits/{fit}/progress.json')
        module = load_fusion_snapshot_cpu(row['checkpoint'],row['checkpoint_sha256'],'native',row,arm,progress)
        rows.append(row)
        modules[row['id']] = module.cuda().float().eval().requires_grad_(False)
    detector = OnlineNativeDetector(teacher,rows,modules,(800,1440),calibration)
    for seq in sequences:
        split = 'dev' if seq in proto['dev'] else 'train'
        assert seq in proto[split]
        base = 'tracklet_permanence_20261127_r2/cache/dev' if split=='dev' else 'candidate_train_bank_20261127/cache'
        reference = work/base/(seq+'.npz')
        meta = read(reference.with_suffix('.json'))
        assert digest(reference)==meta['sha256'] and not meta['future_frame_input']
        with np.load(reference) as z:
            offsets,d = z['offsets'],z['detections']
        n = len(offsets)-1
        first = 1 if prefix or split=='dev' else n*4//5+1
        stop = 8 if prefix else n
        buffers = {name:[] for name in modules}
        directory = OUT/('np_controls_prefix' if prefix else 'np_controls')/seq
        if not prefix:
            assert read(OUT/'np_controls_prefix'/seq/'complete.json')['frames']==8
        directory.mkdir(parents=True,exist_ok=False)
        deviations = []
        for f in range(1,stop+1):
            bgr = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'))
            ir = cv2.imread(str(Path(plan['generated_ir_root'])/split/seq/'infrared_diffv2ir'/f'{f:06d}.png'),-1)
            outputs,info = detector.step(bgr,ir,seq,f)
            assert not info['GT_read'] and not info['future_frame_input']
            current = outputs['NP_temporal_ir_e06']
            old = d[offsets[f-1]:offsets[f]]
            if prefix or split=='dev':
                np.testing.assert_array_equal(current,old)
            elif not np.array_equal(current,old):
                deviations.append(dict(frame=f,now=len(current),old=len(old),
                    max_abs_by_column=np.abs(current-old).max(0).tolist() if current.shape==old.shape else None))
            if f>=first:
                for key,v in outputs.items():
                    buffers[key].append(v)
        hashes = {}
        for key,values in buffers.items():
            path = directory/(key+'.npz')
            np.savez_compressed(path,detections=np.concatenate(values),offsets=np.r_[0,np.cumsum(list(map(len,values)))],
                                frame_ids=np.arange(first,stop+1))
            hashes[key] = digest(path)
        (directory/'complete.json').write_text(json.dumps(dict(frames=stop-first+1,first=first,
                train_cache_differences=deviations,physical_gpu=index,hashes=hashes,GT_read=False,future_frame_input=False)))
        print(seq,stop,flush=True)


if __name__=='__main__':
    run([name for name in sys.argv[1:] if name!='--prefix'],'--prefix' in sys.argv)
