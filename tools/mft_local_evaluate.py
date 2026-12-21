"""Four-device validation after local fits with a barrier after each stage."""
import json
import os
import subprocess
import sys
import time
from tools.mft_interaction_queue import idle,out


def execute(stage,jobs,devices):
    todo = [cmd for group in jobs for cmd in group]
    workers,completed = {},{}
    while todo or workers:
        for index,(seq,worker) in list(workers.items()):
            if worker.poll() is not None:
                completed[seq] = dict(index=index,code=worker.returncode)
                del workers[index]
                if worker.returncode:
                    todo.clear()
        free = idle()
        for index,uuid in devices.items():
            if not todo or index in workers or free.get(index)!=uuid:
                continue
            cmd = todo.pop(0)
            seq = cmd[2]
            with (out/'local'/f'{stage}_{seq}.log').open('x') as stream:
                env = dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=index)
                worker = subprocess.Popen([sys.executable,'-u',*cmd],stdout=stream,stderr=subprocess.STDOUT,env=env)
            workers[index] = seq,worker
        if todo or workers:
            time.sleep(20)
    (out/'local'/f'{stage}_exit.json').write_text(json.dumps(completed))
    assert len(completed)==8 and not any(r['code'] for r in completed.values())


def main():
    complete = out/'local/fit_exit.json'
    while not complete.exists():
        smoke = complete.with_name('smoke_exit.json')
        if smoke.exists():
            assert not any(json.loads(smoke.read_text()).values())
        time.sleep(60)
    assert not any(json.loads(complete.read_text()).values())
    devices = json.loads((out/'control_prefix_result.json').read_text())['devices']
    groups = [['BT-005'],['SN-013'],['PF-001'],['MSK-002','SN-015','BT-001','BT-003','SN-001']]
    for prefix in [True,False]:
        jobs = [[['tools/mft_interaction_inference.py','dev' if j<2 else 'train',s,'--local']+
                 (['--prefix'] if prefix else []) for s in seqs] for j,seqs in enumerate(groups)]
        execute('local_prefix' if prefix else 'local_full',jobs,devices)
    with (out/'local/replay.log').open('x') as log:
        subprocess.run([sys.executable,'tools/mft_interaction_replay.py','--local'],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':
    main()
