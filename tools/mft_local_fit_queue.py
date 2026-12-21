"""Use the same four verified A100 devices after matched interaction and retrieval fits."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.mft_interaction_queue import idle,out,ROOT


def run():
    config = json.loads((ROOT/'configs/mft_local_contrast_v1.json').read_text())
    directory = Path(config['external_root'])
    directory.mkdir(exist_ok=False)
    devices = json.loads((out/'fit_exit.json').read_text())['idle_before']
    assert len(config['assignments'])==4
    for step in ['control_prefix_result','control_full_result','identity_fit_result']:
        path = out/(step+'.json')
        while not path.exists():
            time.sleep(60)
        assert not any(json.loads(path.read_text())['codes'].values())
    for name,steps in [('smoke',20),('fit',0)]:
        while True:
            free = idle()
            if all(free.get(i)==devices[i] for i in config['assignments']):
                break
            time.sleep(30)
        jobs = {}
        for index,(cue,bits) in config['assignments'].items():
            env = dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=index,
                       MFT_INTERACTION_SLOT=index,MFT_INTERACTION_UUID=devices[index])
            with (directory/f'{name}_{index}.log').open('x') as stream:
                cmd = [sys.executable,'-u','tools/train_structural_full_train.py','--cue',cue,
                       '--components',bits,'--local-contrast','--seed','0','--smoke-steps',str(steps)]
                jobs[index] = subprocess.Popen(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
        (directory/f'{name}_start.json').write_text(json.dumps(dict(idle=free,pids={k:j.pid for k,j in jobs.items()})))
        codes = {i:j.wait() for i,j in jobs.items()}
        (directory/f'{name}_exit.json').write_text(json.dumps(codes))
        if any(codes.values()):
            raise RuntimeError('Failed '+name)


if __name__=='__main__':
    run()
