"""Live B1 measurement of the registered diagnostic Full chain, not shared replay."""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.mft_final_matrix import Combined,CASES,check_gpu,models,crop,modalities,FOLDER
from tools.mft_interaction_inference import context,load_bundle,local_specification
from tools.mft_online_cost import single
from tools.mft_low_score_diagnosis import PROTO,PLAN,DATA,WORK
from tools.mft_interaction_queue import idle


@torch.inference_mode()
def main():
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu in idle()
    check_gpu()
    stats = json.loads((WORK/'correlation_cache/calibration.json').read_text())['statistics']
    rows = [r for r in local_specification()['models'] if r['id']=='local_ir_110_s0']
    ctx = context()
    config = ctx[3]
    teacher,loaded,_,_ = load_bundle(dict(models=rows),*ctx[:5])
    adapter = loaded[rows[0]['id']]
    net = models()['ir'].cuda()
    timings = {}
    for seq in PROTO['dev']:
        engine = Combined(CASES['Full'])
        times = []
        for f in range(1,33):
            torch.cuda.synchronize()
            start = time.perf_counter()
            bgr = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'))
            ir = cv2.imread(str(Path(PLAN['generated_ir_root'])/'dev'/seq/'infrared_diffv2ir'/f'{f:06d}.png'),-1)
            assert bgr is not None and ir is not None
            d,ref = single(bgr,ir,teacher,adapter,config,stats,True)
            if len(d):
                x = torch.from_numpy(crop(bgr,ir,d[:,:4])).cuda().permute(0,3,1,2).float()/255
                z = net(*modalities(x,'ir'))[0].cpu().numpy()
            else:
                z = np.empty((0,96),np.float32)
            engine.step(seq,f,dict(ir=d,source=ref),{('ir','ir'):z})
            torch.cuda.synchronize()
            duration = time.perf_counter()-start
            if f>8:
                times.append(duration)
        timings[seq] = times
    result = dict(batch=1,physical_gpu=gpu,warmup_per_sequence=8,timed_per_sequence=24,
                  seconds=timings,fps=48/sum(map(sum,timings.values())),
                  excludes=['loading weights','DiffV2IR and SAM generation','MOT serialization'])
    print(result['fps'])
    with (FOLDER/'full_cost.json').open('x') as f:
        json.dump(result,f,indent=2)


if __name__=='__main__':
    main()
