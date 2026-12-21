"""Restart only IR arms from seed 0 after a network metadata guard failed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.mft_interaction_queue import idle,out
from tools.mft_verify_november_train import LOCAL,digest,MANIFEST

base = out/'local'
arms = {'2':'local_ir_110_s0','4':'uncertainty_only_ir_110_s0'}


def run():
    devices = json.loads((out/'control_prefix_result.json').read_text())['devices']
    backup = base/'original_mount_attempt'
    resume = '--after-smoke' in sys.argv
    if not resume:
        backup.mkdir()
        assert (base/arms['2']/'failure.json').exists() and not (base/'fit_4.log').exists()
        for slot,name in arms.items():
            (base/name).rename(backup/name)
            (base/f'smoke_{slot}.log').rename(backup/f'smoke_{slot}.log')
        (base/'fit_2.log').rename(backup/'fit_2.log')
    while not (LOCAL/'verified.json').exists():
        time.sleep(30)
    proof = json.loads((LOCAL/'verified.json').read_text())
    assert proof['source_manifest_sha256']==digest(MANIFEST)
    for phase,steps in [('smoke',20),('fit',0)]:
        if resume and phase=='smoke':
            info = json.loads((base/'restart_smoke.json').read_text())
            todo,active = [],{}
        else:
            todo,active,info = list(arms),{},{}
        while active or todo:
            free = idle()
            for index,(slot,p) in list(active.items()):
                if p.poll() is not None:
                    info[slot]['exit'] = p.returncode
                    del active[index]
                    if p.returncode:
                        todo.clear()
            for index,uuid in devices.items():
                if index in active or not todo or free.get(index)!=uuid:
                    continue
                slot = todo.pop(0)
                env = dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=index,
                           MFT_INTERACTION_SLOT=slot,MFT_INTERACTION_UUID=uuid)
                cmd = [sys.executable,'-u','tools/mft_train_verified_ir.py','--local-contrast','--seed','0',
                       '--cue','ir','--components','110','--smoke-steps',str(steps)]
                with (base/f'{phase}_{slot}.log').open('x') as log:
                    p = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                active[index] = slot,p
                info[slot] = dict(index=index,uuid=uuid,pid=p.pid,start=time.time())
            (base/f'restart_{phase}.json').write_text(json.dumps(info,indent=2))
            if active or todo:
                time.sleep(15)
        assert all(r['exit']==0 for r in info.values()) and len(info)==2
        if phase=='smoke':
            for name in arms.values():
                paths = [folder/name/'smoke_20/history.json' for folder in [backup,base]]
                a,b = (json.loads(p.read_text()) for p in paths)
                assert len(a)==len(b)==1 and a[0]['steps']==b[0]['steps']==20
                assert a[0]['sample_digest']==b[0]['sample_digest']
                diff = [abs(x-y) for x,y in zip(a[0]['loss'],b[0]['loss'])]
                assert len(diff)==5 and all(v<1e-6 for v in diff)
                (base/name/'smoke_comparison.json').write_text(json.dumps(
                    dict(original=a,verified_snapshot=b,absolute_difference=diff,bit_exact=(a==b)),indent=2))
    while not (base/'fit_exit.json').exists():
        time.sleep(30)
    codes = json.loads((base/'fit_exit.json').read_text())
    assert codes['0']==codes['1']==0 and codes['2']!=0
    (base/'fit_exit.json').rename(backup/'fit_exit.json')
    codes.update({slot:record['exit'] for slot,record in info.items()})
    (base/'fit_exit.json').write_text(json.dumps(codes))


if __name__=='__main__':
    run()
