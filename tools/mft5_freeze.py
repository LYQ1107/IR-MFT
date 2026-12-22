"""Deterministic preregistered choice, followed by a separate pre-Test lock."""
from datetime import datetime, timezone
import json
import sys
from pathlib import Path
from tools.mft5_tracker import CANDIDATES,matrix
from tools.mft5_bank import ROOT,PLAN,G,DOC,digest,PRIOR,ARCH,SPEED,WORK,REID,GPU

KEYS=['HOTA','DetA','AssA','IDF1','MOTA','IDSW']


def summary(stage,split):
    data=json.loads((G/stage/split/'scores.json').read_text())
    return {k:{a:v['COMBINED'][a] for a in KEYS} for k,v in data.items()}


def choose():
    scores={s:summary('selection',s) for s in ['train','dev']}
    ranking={}
    for name in CANDIDATES:
        if scores['dev'][name]['HOTA']<scores['dev']['q999']['HOTA']:continue
        if any(t[name]['DetA']<t['q999']['DetA']-.10 for t in scores.values()):continue
        if name=='plain':continue
        rows=[t[name] for t in scores.values()]
        ranking[name]=sum(r['HOTA']+.25*r['AssA']+.1*r['IDF1']-.01*r['IDSW'] for r in rows)/2
    name=max(ranking,key=ranking.get)
    return dict(selection_metrics=scores,eligible_scores=ranking,winner=name,selected=CANDIDATES[name])


def freeze():
    choice=choose()
    assert choice==json.loads((G/'selection.json').read_text())
    cases=matrix(choice['selected'])
    dev=summary('validation','dev')
    assert set(cases)==set(dev)
    assert dev['Ours']==choice['selection_metrics']['dev'][choice['winner']]
    prior=json.loads(PRIOR.read_text())
    assets=[ARCH,SPEED,REID,PRIOR,WORK/'correlation_cache/calibration.json',
        Path(json.loads((ROOT/'configs/perceptual_correlation_repair_20261123.json').read_text())['source_RGB_checkpoint'])]
    for path,sha in prior['weights'].items():
        if 'local/' not in path and ('110_s0' in path or path.endswith('fish_rgb.pt')):
            assert digest(Path(path))==sha
            assets.append(Path(path))
    sources=list(ROOT.glob('tools/mft5_*.py'))+[ROOT/'tests/test_mft5.py',DOC/'PREREG_ZH.md']
    sources.extend(ROOT/p for p in prior['sources'] if 'local' not in p)
    sources.extend(ROOT/'tools'/p for p in ('mft_archive_reasoning.py','mft_candidate_risk_teacher.py',
        'mft_candidate_risk_features.py','mft_online_cost.py','extract_perceptual_mft_features.py',
        'eval_mft26ir.py','mft_low_score_diagnosis.py'))
    sources.extend([ROOT/'configs/perceptual_mft_20261122.json',ROOT/'yolox/tracker/perceptual_features.py'])
    for stage in ['selection_train','selection_dev','validation_dev']:
        sources.append(DOC/stage/'metrics47.csv')
    sources.extend([DOC/'engineering.json', ROOT/'tools/structural_grid.py', ROOT/'tools/structural_correspondence.py',
        ROOT/'tools/structural_relative_inference.py',ROOT/'tools/extract_structural_relative.py',
        ROOT/'tools/indexed_postprocess.py',ROOT/'yolox/models/structural_factorial_repair.py',
        ROOT/'yolox/models/frozen_head_repair.py',ROOT/'yolox/tracker/foveated_regions.py',
        ROOT/'configs/perceptual_correlation_repair_20261123.json'])
    hashes={str(p.relative_to(ROOT)):digest(p) for p in sources}
    hashes.update({str(p):digest(p) for p in assets})
    data=dict(**choice,cases=cases,dev=dev,seed=0,physical_gpu=5,uuid=GPU,artifacts=hashes,
              created=datetime.now(timezone.utc).isoformat(),rule='0289108',test_policy='all cases, no reselection')
    with (DOC/'freeze.json').open('x') as f:json.dump(data,f,indent=2)


if __name__=='__main__':
    if sys.argv[1]=='choose':
        choice=choose()
        print(choice)
        (G/'selection.json').write_text(json.dumps(choice,indent=2))
    elif sys.argv[1]=='freeze':freeze()
