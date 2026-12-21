"""Select four idle physical A100s and run guarded matched interaction fits."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
cfg = json.loads(Path('configs/mft_four_gpu_interaction.json').read_text())
out = Path(cfg['external_root'])
out.mkdir(exist_ok=True)
state = out / 'queue.json'


def save(**details):
    tmp = state.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(unix=time.time(), **details), indent=2))
    tmp.replace(state)


def idle():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    devices = {}
    for row in rows.splitlines():
        index, name, uuid, mem, busy = row.split(', ')
        if index in os.environ.get('MFT_EXCLUDE_GPUS','').split(','):
            continue
        if 'A100' in name and '40GB' in name and int(mem) < 64 and int(busy) == 0:
            devices[index] = uuid
    return devices


def main():
    if state.exists():
        raise RuntimeError('Existing controller record')
    slots = list(cfg['assignments'])
    mapping = {}
    for phase, steps in [('smoke', 20), ('fit', 0)]:
        while True:
            free = idle()
            if not mapping and len(free) >= 4:
                chosen = sorted(free, key=lambda i: int(i))[:4]
                mapping = dict(zip(slots, chosen))
            if mapping and all(i in free for i in mapping.values()):
                break
            save(stage='waiting_'+phase, idle=free, mapping=mapping)
            time.sleep(30)
        jobs = {}
        for slot, index in mapping.items():
            cue, bits = cfg['assignments'][slot]
            cmd = [sys.executable, '-u', 'tools/train_structural_full_train.py',
                   '--interaction', '--seed', '0', '--cue', cue, '--components', bits,
                   '--smoke-steps', str(steps)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=index, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                       MFT_INTERACTION_SLOT=slot, MFT_INTERACTION_UUID=free[index])
            with (out / f'{phase}_{slot}.log').open('x') as log:
                jobs[slot] = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        save(stage=phase, mapping=mapping, idle_before=free, pids={s:j.pid for s,j in jobs.items()})
        codes = {s:j.wait() for s,j in jobs.items()}
        (out / f'{phase}_exit.json').write_text(json.dumps(dict(mapping=mapping, codes=codes, idle_before=free)))
        if any(codes.values()):
            save(stage='failed_'+phase, codes=codes, mapping=mapping)
            sys.exit(1)
    save(stage='fits_complete', mapping=mapping)


if __name__ == '__main__':
    main()
