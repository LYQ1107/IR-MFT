"""Byte-verified temporary Train staging to survive network mount metadata changes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

from tools.mft_low_score_diagnosis import WORK,OUT,PLAN,PROTO,digest

MANIFEST = WORK/'structural_full_train_fit/ir_110_s0/source_image_content_manifest.json'
LOCAL = OUT/'verified_november'


def stage(row):
    seq = row['sequence']
    assert seq in PROTO['train']
    rel = Path('train')/seq/'infrared_diffv2ir'/('%06d.png'%row['frame'])
    source = Path(PLAN['generated_ir_root'])/rel
    dest = LOCAL/rel
    dest.parent.mkdir(exist_ok=True,parents=True)
    buf = source.read_bytes()
    sha = hashlib.sha256(buf).hexdigest()
    if len(buf)!=row['bytes'] or sha!=row['sha256']:
        raise ValueError(f'Content mismatch {rel} {sha}')
    if not dest.exists():
        with dest.open('xb') as stream:
            stream.write(buf)
    assert digest(dest)==row['sha256']
    return len(buf)


def main():
    rows = [r for r in json.loads(MANIFEST.read_text()) if r['modality']=='ir']
    assert len(rows)==len({(r['sequence'],r['frame']) for r in rows})==27251
    size = sum(r['bytes'] for r in rows)
    assert size<12*2**30 and shutil.disk_usage(OUT).free>size+100*2**30
    print('staging',size,flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        total = 0
        for i,n in enumerate(pool.map(stage,rows),1):
            total += n
            if i%1000==0:
                print('verified',i,flush=True)
    assert total==size
    (LOCAL/'verified.json').write_text(json.dumps(dict(frames=len(rows),bytes=total,
        source_manifest_sha256=digest(MANIFEST),root=PLAN['generated_ir_root']),indent=2))


if __name__=='__main__':
    main()
