"""Bounded queue, no Test release without a file-hash freeze."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tools.mft_interaction_queue import idle,out

root = out/'matrix'


def execute(split,seqs,prefix):
    stage = split+('_prefix' if prefix else '')
    folder = root/stage
    folder.mkdir(exist_ok=True,parents=True)
    devices = json.loads((out/'control_prefix_result.json').read_text())['devices']
    todo = [s for s in seqs if not (folder/(s+'.json')).exists()]
    active = {}
    failed = False
    while todo or active:
        for index,(seq,job) in list(active.items()):
            if job.poll() is not None:
                failed |= job.returncode!=0
                del active[index]
        free = idle()
        for index,uuid in devices.items():
            if failed or not todo or index in active or free.get(index)!=uuid:
                continue
            seq = todo.pop(0)
            cmd = [sys.executable,'-u','tools/mft_final_matrix.py',split,seq]+(['--prefix'] if prefix else [])
            with (folder/(seq+'.log')).open('a') as stream:
                env = dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=index)
                job = subprocess.Popen(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
            active[index] = seq,job
        if failed and not active:
            raise RuntimeError(stage)
        if active or todo:
            time.sleep(15)
    total = sum(json.loads((folder/(s+'.json')).read_text())['frames'] for s in seqs)
    assert total==(8*len(seqs) if prefix else dict(train=5451,dev=4834,test=15985)[split])


if __name__=='__main__':
    groups = {'test':['SN-009','SN-011','PF-002','SN-014','BT-004','MSK-003','BT-002']} if '--test' in sys.argv else {
        'train':['PF-001','SN-015','BT-001','MSK-002','SN-001','BT-003'],'dev':['SN-013','BT-005']}
    for prefix in (True,False):
        for split,seqs in groups.items():
            execute(split,seqs,prefix)
            if not prefix:
                with (root/(split+'_evaluation.log')).open('a') as stream:
                    subprocess.run([sys.executable,'tools/mft_matrix_eval.py',split],check=True,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=stream,stderr=subprocess.STDOUT)
