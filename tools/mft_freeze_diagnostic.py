"""Register the entire unchanged diagnostic matrix only after Train/Dev completion."""
import json
from datetime import datetime,timezone
from pathlib import Path

from tools.mft_final_matrix import ROOT,FOLDER,SPEC,CASES,NAMES
from tools.mft_interaction_inference import specification,local_specification
from tools.mft_low_score_diagnosis import OUT,digest,PROTO
from tools.mft_report_matrix import audit


def freeze():
    prior = {}
    for split,frames in [('train',5451),('dev',4834)]:
        folder = FOLDER/split
        metrics = json.loads((folder/'audit.json').read_text())
        assert set(metrics)==set(CASES)
        for seq in PROTO[split]:
            assert json.loads((folder/(seq+'.json')).read_text())['config']==digest(SPEC)
        for name in CASES:
            assert metrics[name]==audit(folder/name/'trackeval_output/pedestrian_detailed.csv',PROTO[split],frames)
        prior[split] = digest(folder/'audit.json')
    sources = [SPEC,ROOT/'configs/mft_fish_crop_v1.json',ROOT/'configs/mft_temporal_support_v2.json',
               ROOT/'configs/mft_local_contrast_v1.json',ROOT/'configs/cfp/protocol_v2.json',
               ROOT/'yolox/models/mft_fish_identity.py',ROOT/'yolox/models/mft_local_contrast.py',
               ROOT/'yolox/tracker/byte_tracker.py',ROOT/'tools/extract_structural_full_train.py']
    sources += [ROOT/f'tools/mft_{n}.py' for n in ['final_matrix','matrix_queue','matrix_eval','final_test_frames',
        'low_score_diagnosis','interaction_inference','fish_tracker','fish_dev','fish_crops','temporal_support',
        'protected_peripheral','report_matrix','proposal_quality']]
    weights = [OUT/f'fish_{k}.pt' for k in ['ir','gray','rgb']]
    for m in specification()['models']+local_specification()['models']:
        if m['id'] in NAMES.values() and 'checkpoint' in m:
            weights.append(Path(m['checkpoint']))
    record = dict(utc=datetime.now(timezone.utc).isoformat(),selection='diagnostic_only',previous=prior,
        policy='All 30 unchanged cases. No Test ranking, reselection, additional seed or adjustment. PP remains prior reference.',
        sources={str(p.relative_to(ROOT)):digest(p) for p in sources},weights={str(p):digest(p) for p in weights})
    with (FOLDER/'freeze.json').open('x') as f:
        json.dump(record,f,indent=2)


if __name__=='__main__':
    freeze()
