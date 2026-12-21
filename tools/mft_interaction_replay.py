"""Original ByteTrack and TrackEval, matched fixed epoch, Dev only."""
import csv
import json
import sys
from types import SimpleNamespace

import numpy as np

from tools.eval_mft26ir import run_trackeval,write_sequence_results
from tools.mft_low_score_diagnosis import WORK, OUT, PLAN, PROTO, digest, load
from tools.mft_interaction_inference import specification
from yolox.tracker.byte_tracker import BYTETracker


def tracker(det,offsets):
    backend = BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=25)
    rows = []
    for f,(a,b) in enumerate(zip(offsets,offsets[1:]),1):
        targets = backend.update(det[a:b].copy(),(1,1),(1,1))
        rows.extend((f,t.tlwh.copy(),t.track_id,t.score) for t in targets if t.tlwh[2]*t.tlwh[3]>100)
    return rows


def replay(name,check=False,root=OUT):
    out = root/('dev_replay_check' if check else 'dev_replay')/name
    out.mkdir(parents=True,exist_ok=False)
    manifests = {}
    for seq in PROTO['dev']:
        if check:
            offsets,det,sha = load(seq,name)
        else:
            source = root/'interaction_predictions/dev'/seq
            info = json.loads((source/'complete.json').read_text())
            assert not info['GT_read'] and not info['future_frame_input']
            sha = info['outputs'][name]['sha256']
            path = source/(name+'.npz')
            assert digest(path)==sha
            with np.load(path) as z:
                offsets,det = z['offsets'],z['detections']
                np.testing.assert_array_equal(z['frame_ids'],np.arange(1,len(offsets)))
                assert offsets[-1]==len(det)
        rows = tracker(det,offsets)
        target = out/'track_results'/(seq+'.txt')
        write_sequence_results(str(target),rows)
        manifests[seq] = dict(frames=len(offsets)-1,source=sha,output=digest(target))
        if check:
            assert digest(target)==digest(WORK/'structural_full_train_dev'/name/'track_results'/target.name)
    assert sum(m['frames'] for m in manifests.values())==4834
    (out/'manifest.json').write_text(json.dumps(manifests,indent=2))
    e = PLAN['evaluation']
    summary = run_trackeval(str(out/'track_results'),e['GT_root'],str(out),PROTO['dev'],e['TrackEval_root'],data_split='train')
    path = out/'trackeval_output/pedestrian_detailed.csv'
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows)==3 and len(rows[0])==276 and rows[-1]['seq']=='COMBINED'
    if check:
        other = WORK/'structural_full_train_dev'/name/'trackeval_output'/path.name
        assert digest(path)==digest(other)
    values = {r['seq']:100*float(r['HOTA___AUC']) for r in rows}
    (out/'metrics.json').write_text(json.dumps(dict(summary=summary,hota=values),indent=2))
    return values


if __name__=='__main__':
    if '--check' in sys.argv:
        print(replay('FT_ir_110_s0_e72_raw',True))
    elif '--local' in sys.argv:
        from tools.mft_interaction_inference import local_specification
        results = {m['id']:replay(m['id'],root=OUT/'local') for m in local_specification()['models']}
        (OUT/'local/dev_hota.json').write_text(json.dumps(results,indent=2))
    else:
        results = {m['id']:replay(m['id']) for m in specification()['models']}
        contrasts = {}
        for seq in [*PROTO['dev'],'COMBINED']:
            delta = {cue:results[f'FT_{cue}_111_s0_e72_raw'][seq]-results[f'FT_{cue}_101_s0_e72_raw'][seq]
                     for cue in ['ir','rgb','gray']}
            contrasts[seq] = dict(delta=delta,vs_rgb=delta['ir']-delta['rgb'],vs_gray=delta['ir']-delta['gray'])
        (OUT/'interaction_dev.json').write_text(json.dumps(dict(results=results,contrasts=contrasts),indent=2))
