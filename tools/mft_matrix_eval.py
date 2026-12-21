"""Offline evaluation only. Require complete, checksummed prediction coverage."""
import json
import sys
from pathlib import Path

from tools.eval_mft26ir import run_trackeval
from tools.mft_low_score_diagnosis import OUT,ROOT,PROTO,PLAN,digest
from tools.mft_report_matrix import audit


def evaluate(split):
    assert split in ['train','dev','test']
    seqs = PROTO['historical_test' if split=='test' else split]
    folder = OUT/'matrix'/split
    spec = ROOT/'configs/mft_final_diagnostic.json'
    cases = json.loads(spec.read_text())['cases']
    manifests = {s:json.loads((folder/(s+'.json')).read_text()) for s in seqs}
    total = sum(r['frames'] for r in manifests.values())
    assert total==dict(dev=4834,train=5451,test=15985)[split]
    for seq,record in manifests.items():
        assert record['config']==digest(spec) and not record['inference_GT'] and not record['future']
        assert set(record['hashes'])==set(cases)
        for name,sha in record['hashes'].items():
            assert digest(folder/name/'track_results'/(seq+'.txt'))==sha
    e = PLAN['evaluation']
    gt = e['GT_root'] if split!='train' else str(OUT/'fish_tracker_train/evaluation_only')
    result = {}
    for name in cases:
        p = folder/name
        raw = p/'trackeval_output/pedestrian_detailed.csv'
        if not raw.exists():
            run_trackeval(str(p/'track_results'),gt,str(p),seqs,e['TrackEval_root'],
                          data_split='test' if split=='test' else 'train')
        result[name] = audit(raw,seqs,total)
        print(name,result[name]['COMBINED']['HOTA'],flush=True)
    for name in ['Full_missing','M1_missing','SC_missing']:
        assert result[name]==result['RGB']
    (folder/'audit.json').write_text(json.dumps(result))


if __name__=='__main__':
    evaluate(sys.argv[1])
