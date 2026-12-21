"""Four-device validation after local fits with a barrier after each stage."""
import json
import os
import subprocess
import sys
import time
from tools.mft_after_interaction import execute,out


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
