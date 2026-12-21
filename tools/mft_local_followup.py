"""Run protected CPU replay and live B1 measurements after validation extraction."""
import json
import os
import subprocess
import sys
import time
from tools.mft_interaction_queue import idle,out


def main():
    folder = out/'local'
    ready = folder/'local_full_exit.json'
    while not ready.exists():
        for stage in ['smoke','fit','local_prefix']:
            record = folder/(stage+'_exit.json')
            if record.exists():
                codes = json.loads(record.read_text()).values()
                assert all((v['code'] if isinstance(v,dict) else v)==0 for v in codes)
        time.sleep(60)
    codes = json.loads(ready.read_text())
    assert len(codes)==8 and all(c['code']==0 for c in codes.values())
    with (folder/'joint.log').open('x') as stream:
        cpu = subprocess.Popen([sys.executable,'-u','tools/mft_local_joint.py'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),
                               stdout=stream,stderr=subprocess.STDOUT)
    devices = json.loads((out/'control_prefix_result.json').read_text())['devices']
    while True:
        free = idle()
        index = next((i for i,u in devices.items() if free.get(i)==u),None)
        if index is not None:
            break
        time.sleep(30)
    with (folder/'cost.log').open('x') as stream:
        code = subprocess.call([sys.executable,'-u','tools/mft_online_cost.py'],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=index),stdout=stream,stderr=subprocess.STDOUT)
    assert cpu.wait()==0 and code==0


if __name__=='__main__':
    main()
