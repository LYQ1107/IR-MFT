"""Read-only generation after freeze, no labels or previous Test output in the model."""
import configparser
import json
from pathlib import Path

import cv2
import numpy as np

from tools.mft_low_score_diagnosis import PLAN,WORK
from tools.mft_interaction_inference import (context,load_bundle,specification,local_specification,
                                              prepare,predict)


def produce(seq,prefix):
    from tools.mft_final_matrix import authorized,NAMES
    authorized('test',seq)
    data = Path(PLAN['data_root'])/'test'
    ini = configparser.ConfigParser()
    ini.read(data/seq/'seqinfo.ini')
    n = 8 if prefix else int(ini['Sequence']['seqLength'])
    variants = specification()['models']+local_specification()['models'][1:]
    spec = dict(models=[m for m in variants if m['id'] in NAMES.values()])
    assert len(spec['models'])==len(NAMES)
    plan,study,study_path,config,cfgpath,_ = context()
    teacher,loaded,_,_ = load_bundle(spec,plan,study,study_path,config,cfgpath)
    stats = json.loads((WORK/'correlation_cache/calibration.json').read_text())['statistics']
    for first in range(1,n+1,4):
        frames = list(range(first,min(first+4,n+1)))
        batch = prepare(seq,'test',frames,config['inference_input_hw'],stats,data=data)
        values = predict(batch,teacher,loaded,spec,config['architecture']['semantic_logit_bound'])
        for j,f in enumerate(frames):
            bgr = cv2.imread(str(data/seq/'visible'/f'{f:06d}.jpg'))
            ir = cv2.imread(str(Path(plan['generated_ir_root'])/'test'/seq/'infrared_diffv2ir'/f'{f:06d}.png'),-1)
            assert ir is not None and ir.dtype==np.uint8 and ir.shape==bgr.shape[:2]
            yield bgr,ir,{k:values[name][j] for k,name in NAMES.items()}
