"""Single-frame live benchmark. No cached detections, GT, generation or model load timed."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch

from tools.mft_interaction_inference import (context, load_bundle, specification, local_specification,
    exact_half_preproc, auxiliary_input, structural_grid, head_predictions, indexed_postprocess,
    detections, decoded_relative_response, postprocess)
from tools.mft_low_score_diagnosis import OUT,PLAN,DATA,PROTO,WORK
from tools.mft_interaction_queue import idle
from yolox.tracker.byte_tracker import BYTETracker


@torch.inference_mode()
def single(bgr,ir,teacher,adapter,config,stats,with_reference=False):
    hw = config['inference_input_hw']
    def to_gpu(array):
        return torch.from_numpy(array[None]).cuda()
    image,ratio = exact_half_preproc(bgr,hw,(.485,.456,.406),(.229,.224,.225))
    primary = teacher.backbone(to_gpu(image))
    anchors = teacher.head(primary)
    if adapter is None or ir is None:
        return detections(postprocess(anchors,1,.1,.7)[0],ratio)
    assert ir.shape==bgr.shape[:2] and ir.ndim==2
    norm = stats['ir']
    aux = auxiliary_input(ir,hw,norm['mean'],norm['std'])[0]
    second = teacher.backbone(to_gpu(aux))
    query,qv = structural_grid(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),hw)
    key,kv = structural_grid(ir,hw)
    raw,_ = head_predictions(teacher.head,primary)
    scores = []
    offset = 0
    for feature in primary:
        n = feature.shape[-2]*feature.shape[-1]
        level = anchors[:,offset:offset+n]
        scores.append((level[:,:,4]*level[:,:,5]).reshape(1,1,*feature.shape[-2:]))
        offset += n
    args = primary,second,scores,to_gpu(query),to_gpu(key),to_gpu(qv),to_gpu(kv),bool(ir.min()!=ir.max())
    current = head_predictions(teacher.head,adapter(*args))[0]
    null = head_predictions(teacher.head,adapter(*args,null=True))[0]
    pred = decoded_relative_response(current,null,raw,anchors,True,config['architecture']['semantic_logit_bound'])
    outputs,_ = indexed_postprocess(pred,1,.1,.7)
    detected = detections(outputs[0],ratio)
    if with_reference:
        return detected,detections(postprocess(anchors.clone(),1,.1,.7)[0],ratio)
    return detected


def main():
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    uuid = json.loads((OUT/'control_prefix_result.json').read_text())['devices'][gpu]
    assert idle().get(gpu)==uuid
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==uuid.removeprefix('GPU-')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    plan,study,study_path,config,config_path,_ = context()
    stats = json.loads((WORK/'correlation_cache/calibration.json').read_text())['statistics']
    names = ['CG3_source_RGB','FT_ir_110_s0_e72_raw','local_ir_110_s0']
    specs = specification()['models']+local_specification()['models'][1:]
    models = [row for row in specs if row['id'] in names]
    assert len(models)==3
    teacher,loaded,_,_ = load_bundle(dict(models=models),plan,study,study_path,config,config_path)
    result = dict(physical=gpu,uuid=uuid,batch=1,warmup_per_sequence=8,frames_per_sequence=24,
                  excludes=['model loading','file serialization','offline generation'],timings={})
    for name in names:
        adapter = loaded[name]
        times = {}
        for seq in PROTO['dev']:
            core = BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=25)
            times[seq] = []
            for f in range(1,33):
                torch.cuda.synchronize()
                start = time.perf_counter()
                rgb = cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'))
                ir = None
                if adapter is not None:
                    ir = cv2.imread(str(Path(PLAN['generated_ir_root'])/'dev'/seq/'infrared_diffv2ir'/f'{f:06d}.png'),-1)
                    assert ir is not None
                det = single(rgb,ir,teacher,adapter,config,stats)
                targets = core.update(det,(1,1),(1,1))
                rows = [(t.track_id,t.tlwh.copy(),t.score) for t in targets if t.tlwh[2]*t.tlwh[3]>100]
                torch.cuda.synchronize()
                duration = time.perf_counter()-start
                if f>8:
                    times[seq].append(duration)
        result['timings'][name] = dict(seconds=times,fps=48/sum(map(sum,times.values())))
    with (OUT/'local/online_cost.json').open('x') as f:
        json.dump(result,f,indent=2)


if __name__=='__main__':
    main()
