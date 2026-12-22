"""Synchronized online B=1, one input only per trial. No detection/appearance caches."""
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from tools.mft_online_cost import single
from tools.mft5_bank import DOC,GPU,DATA,PLAN,PROTO,NAMES,gpu,detector,encoders,encode,check
from tools.mft5_tracker import Pipeline


@torch.inference_mode()
def main():
    gpu()
    cases=check()['cases']
    teacher,loaded,_,config,stats=detector({k:NAMES[k] for k in ['base','ir']})
    summary={}
    for name in ['ByteTrack','SC','Ours']:
        c=cases[name]
        nets=encoders([c['encoder']]) if name=='Ours' else {}
        timings={}
        for seq in PROTO['dev']:
            pipe=Pipeline(c)
            samples=[]
            for f in range(1,33):
                torch.cuda.synchronize()
                start=time.perf_counter()
                img=cv2.imread(str(DATA/seq/'visible'/f'{f:06d}.jpg'))
                ir=None
                if name!='ByteTrack':
                    ir=cv2.imread(str(Path(PLAN['generated_ir_root'])/'dev'/seq/'infrared_diffv2ir'/f'{f:06d}.png'),-1)
                    assert ir is not None
                d=single(img,ir,teacher,loaded[NAMES['ir']],config,stats)
                z=encode(img,d[:,:4],nets)[c['encoder']] if nets else np.ones((len(d),1),np.float32)
                pipe.step(seq,f,d,z)
                torch.cuda.synchronize()
                if f>8:samples.append(time.perf_counter()-start)
            timings[seq]=samples
        seconds=np.array(list(timings.values())).ravel()
        summary[name]=dict(seconds=timings,mean_ms=1000*seconds.mean(),p95_ms=1000*np.percentile(seconds,95),
                           fps=1/seconds.mean())
        print(name,summary[name]['fps'],flush=True)
    result=dict(physical_gpu=5,uuid=GPU,batch=1,warmup=8,measured_per_sequence=24,timings=summary,
                excluded=['model initialization','SAM and DiffV2IR','MOT writing'])
    (DOC/'online.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
