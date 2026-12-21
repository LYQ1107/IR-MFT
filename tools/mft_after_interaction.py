"""Run the registered Train/Dev jobs only after four successful full fits."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.mft_interaction_queue import idle, out


def execute(stage, jobs, mapping):
    while True:
        free = idle()
        if all(free.get(i)==uuid for i,uuid in mapping.items()):
            break
        time.sleep(60)
    pending = {}
    for index,commands in zip(mapping,jobs):
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=index,CUDA_DEVICE_ORDER='PCI_BUS_ID')
        with (out/f'{stage}_gpu{index}.log').open('x') as log:
            pending[index] = subprocess.Popen([sys.executable,'-u',__file__,'--worker',json.dumps(commands)],
                                              stdout=log,stderr=subprocess.STDOUT,env=env)
    result = {index:p.wait() for index,p in pending.items()}
    (out/f'{stage}_result.json').write_text(json.dumps(dict(codes=result,devices=mapping)))
    if any(result.values()):
        raise RuntimeError('Stopped after '+stage)


def main():
    while not (out/'fit_exit.json').exists():
        status = json.loads((out/'queue.json').read_text())
        if status['stage'].startswith('failed'):
            raise RuntimeError('Training failed')
        time.sleep(60)
    proof = json.loads((out/'fit_exit.json').read_text())
    assert not any(proof['codes'].values())
    devices = {i:proof['idle_before'][i] for i in proof['mapping'].values()}
    assert len(devices)==4
    groups = [['BT-005'],['SN-013'],['PF-001'],['MSK-002','SN-015','BT-001','BT-003','SN-001']]
    for prefix in [True,False]:
        jobs = [[['tools/mft_interaction_inference.py','dev' if j<2 else 'train',s]+(['--prefix'] if prefix else [])
                 for s in seqs] for j,seqs in enumerate(groups)]
        execute('control_prefix' if prefix else 'control_full',jobs,devices)
    jobs = [[['tools/train_mft_fish_identity.py','--mode',cue]] for cue in ('rgb','gray','ir')]
    execute('identity_fit',jobs,devices)


if __name__=='__main__':
    if sys.argv[1:2]==['--worker']:
        for args in json.loads(sys.argv[2]):
            subprocess.run([sys.executable,'-u',*args],check=True)
    else:
        main()
