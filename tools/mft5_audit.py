"""Independent offline audit. Reads immutable primary and replay MOT. No tracker imports."""
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from tools.eval_mft26ir import run_trackeval
from tools.mft_report_matrix import audit,ROOT,DOC as OLD

DOC=OLD.parent/'mft_gpu5_final'
PLAN=json.loads((ROOT/'configs/perceptual_mft_20261122.json').read_text())
PROTO=json.loads((ROOT/PLAN['protocol']).read_text())
G=Path(PLAN['work_root'])/'mft_gpu5_final'
LENGTHS={'BT-002':493,'BT-004':763,'MSK-003':629,'PF-002':3000,'SN-009':4500,'SN-011':4500,'SN-014':2100}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(name):
    a=G/'test/test'/name
    b=G/'repeat/test'/name
    hashes={}
    for seq,n in LENGTHS.items():
        p=a/'track_results'/(seq+'.txt')
        r=b/'track_results'/p.name
        hashes[seq]=sha(p)
        assert p.read_bytes()==r.read_bytes()
        for file in [p,r]:
            meta=json.loads(file.with_suffix('.json').read_text())
            assert meta['sha']==hashes[seq] and meta['prefix'] and meta['frames']==n
        values=np.loadtxt(p,delimiter=',')
        assert np.isfinite(values).all() and (values[:,4:6]>0).all()
        assert 1<=values[:,0].min() and values[:,0].max()<=n and (np.diff(values[:,0])>=0).all()
        assert len(np.unique(values[:,:2],axis=0))==len(values)
    e=PLAN['evaluation']
    target=G/'audit'/name
    run_trackeval(str(b/'track_results'),e['GT_root'],str(target),list(LENGTHS),e['TrackEval_root'],data_split='test')
    path=DOC/'raw'/(name+'.csv')
    assert path.read_bytes()==(a/'trackeval_output/pedestrian_detailed.csv').read_bytes()
    assert path.read_bytes()==(target/'trackeval_output/pedestrian_detailed.csv').read_bytes()
    if name in ['ByteTrack','SC']:
        reference='RGB' if name=='ByteTrack' else 'SC_IR'
        assert path.read_bytes()==(OLD/'matrix_test/raw'/(reference+'.csv')).read_bytes()
    metrics=audit(path,list(LENGTHS),15985)
    with (DOC/'metrics47.csv').open() as handle:
        published={r['seq']:r for r in csv.DictReader(handle) if r['model']==name}
    assert set(metrics)==set(published)
    for seq,row in metrics.items():
        assert all(float(published[seq][k])==v for k,v in row.items())
    with path.open() as f:
        for row in csv.DictReader(f):
            assert int(row['CLR_Frames'])==LENGTHS.get(row['seq'],15985)
            for threshold in range(5,100,5):
                h,d,s=[float(row[f'{k}___{threshold}']) for k in ['HOTA','DetA','AssA']]
                assert abs(h*h-d*s)<1e-9
            denom=int(row['CLR_TP'])+int(row['CLR_FN'])
            assert abs(float(row['MOTA'])-(int(row['CLR_TP'])-int(row['CLR_FP'])-int(row['IDSW']))/denom)<1e-8
    return dict(mot_sha256=hashes,csv276_sha256=sha(path),mot_and_csv_identical=True,metrics47=True)


def main(commit):
    assert list(LENGTHS)==PROTO['historical_test'] and sum(LENGTHS.values())==15985
    file=DOC/'freeze.json'
    assert file.read_bytes()==subprocess.check_output(['git','show',commit+':'+str(file.relative_to(ROOT))],cwd=ROOT)
    freeze=json.loads(file.read_text())
    for path,expected in freeze['artifacts'].items():assert sha(ROOT/path)==expected
    banks={}
    for seq in LENGTHS:
        gt=Path(PLAN['evaluation']['GT_root'])/'test'/seq/'gt/gt.txt'
        assert sha(gt)==PROTO['derived_gt_sha256']['test/'+seq]
        bank=G/'bank/test'/(seq+'.npz')
        record=json.loads(bank.with_suffix('.json').read_text())
        assert sha(bank)==record['sha'] and record['frames']==LENGTHS[seq]
        assert record['uuid']==freeze['uuid'] and record['gpu']==5 and not record['gt']
        banks[seq]=record
    names=list(freeze['cases'])
    with ProcessPoolExecutor(5) as pool:
        results=dict(zip(names,pool.map(verify,names)))
    assert results['Ours_base']==results['Ours_missing']
    assert results['ByteTrack']==results['missing_ByteTrack']
    report=dict(commit=commit,freeze_sha256=sha(file),frames=15985,banks=banks,verified=results)
    (DOC/'independent_audit.json').write_text(json.dumps(report,indent=2))
    print('verified',len(names),'matrices and',len(names)*7,'trajectory files')


if __name__=='__main__':
    import sys
    main(sys.argv[1])
