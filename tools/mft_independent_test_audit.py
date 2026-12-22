"""Second pass over immutable MOT outputs without importing any detector or tracker."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.eval_mft26ir import run_trackeval
from tools.mft_report_matrix import ROOT,OUT,DOC


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    freeze = json.loads((DOC/'matrix_dev/freeze.json').read_text())
    base = OUT/'matrix'
    assert freeze==json.loads((base/'freeze.json').read_text())
    for key in ('weights','sources'):
        for path,expected in freeze[key].items():
            assert sha(ROOT/path)==expected
    for split,expected in freeze['previous'].items():
        assert sha(base/split/'audit.json')==expected
    plan = json.loads((ROOT/'configs/perceptual_mft_20261122.json').read_text())
    proto = json.loads((ROOT/plan['protocol']).read_text())
    e = plan['evaluation']
    lengths = {'BT-002':493,'BT-004':763,'MSK-003':629,'PF-002':3000,'SN-009':4500,'SN-011':4500,'SN-014':2100}
    assert list(lengths)==proto['historical_test'] and sum(lengths.values())==15985
    names = json.loads((ROOT/'configs/mft_final_diagnostic.json').read_text())['cases']
    folder = base/'test'
    report = {}
    for seq,n in lengths.items():
        gt = Path(e['GT_root'])/'test'/seq/'gt/gt.txt'
        assert sha(gt)==proto['derived_gt_sha256']['test/'+seq]
        meta = json.loads((folder/(seq+'.json')).read_text())
        assert meta['frames']==n and not meta['future'] and not meta['inference_GT']
        assert len(meta['hashes'])==len(names)==30
        for key in ('SC_missing','M1_missing','Full_missing'):
            assert meta['hashes'][key]==meta['hashes']['RGB']
        for name in names:
            file = folder/name/'track_results'/(seq+'.txt')
            assert sha(file)==meta['hashes'][name]
            rows = np.loadtxt(file,delimiter=',')
            assert np.isfinite(rows).all() and (rows[:,4:6]>0).all()
            assert rows[:,0].min()>=1 and rows[:,0].max()<=n and (np.diff(rows[:,0])>=0).all()
            assert len(np.unique(rows[:,:2],axis=0))==len(rows)
    for name in names:
        path = folder/name
        original = path/'trackeval_output/pedestrian_detailed.csv'
        with original.open() as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(reader.fieldnames)==276 and [r['seq'] for r in rows]==[*lengths,'COMBINED']
        for r in rows:
            assert int(r['CLR_Frames'])==lengths.get(r['seq'],15985)
            for a in range(5,100,5):
                h,det,assoc = [float(r[f'{k}___{a}']) for k in ('HOTA','DetA','AssA')]
                assert abs(h*h-det*assoc)<1e-9
            denom = int(r['CLR_TP'])+int(r['CLR_FN'])
            assert abs(float(r['MOTA'])-(int(r['CLR_TP'])-int(r['CLR_FP'])-int(r['IDSW']))/denom)<1e-8
        check = base/'repeat_eval'/name
        run_trackeval(str(path/'track_results'),e['GT_root'],str(check),list(lengths),e['TrackEval_root'],data_split='test')
        repeat = check/'trackeval_output/pedestrian_detailed.csv'
        assert original.read_bytes()==repeat.read_bytes()
        report[name] = dict(csv276_sha256=sha(original),byte_identical_second_pass=True,
                            rows=len(rows),all_19_HOTA_identities=True)
        print(name,'verified',flush=True)
    for name,old in [('RGB','FTT_source_RGB_fresh'),('SC_IR','FTT_no_R_Dev_best')]:
        historical = DOC.parent/'perceptual_20261122_official_tables/structural_full_train_test'/(old+'.csv')
        assert report[name]['csv276_sha256']==sha(historical)
        report[name]['identical_history']=old
    (base/'independent_audit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
