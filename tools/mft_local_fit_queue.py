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
    directory.mkdir(exist_ok=True)
    assert not list(directory.iterdir())
    devices = json.loads((out/'fit_exit.json').read_text())['idle_before']
    assert len(config['assignments'])==4
    for step in ['control_prefix_result','control_full_result','identity_fit_result']:
        path = out/(step+'.json')
        while not path.exists():
            time.sleep(60)
        assert not any(json.loads(path.read_text())['codes'].values())
    for name,steps in [('smoke',20),('fit',0)]:
        todo = list(config['assignments'])
        active,codes,launches = {},{},{}
        while todo or active:
            free = idle()
            for index,(slot,job) in list(active.items()):
                if job.poll() is not None:
                    codes[slot] = job.returncode
                    del active[index]
            if any(codes.values()):
                todo.clear()
            for index in config['assignments']:
                if not todo or index in active or free.get(index)!=devices[index]:
                    continue
                slot = todo.pop(0)
                cue,bits = config['assignments'][slot]
                env = dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=index,
                           MFT_INTERACTION_SLOT=slot,MFT_INTERACTION_UUID=devices[index])
                with (directory/f'{name}_{slot}.log').open('x') as stream:
                    cmd = [sys.executable,'-u','tools/train_structural_full_train.py','--cue',cue,
                           '--components',bits,'--local-contrast','--seed','0','--smoke-steps',str(steps)]
                    job = subprocess.Popen(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
                active[index] = slot,job
                launches[slot] = dict(index=index,uuid=free[index],pid=job.pid,started=time.time())
                (directory/f'{name}_start.json').write_text(json.dumps(launches,indent=2))
            if active or todo:
                time.sleep(15)
        (directory/f'{name}_exit.json').write_text(json.dumps(codes))
        if any(codes.values()):
            raise RuntimeError('Failed '+name)


if __name__=='__main__':
    run()
