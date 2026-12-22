"""Offline evaluation only. Run after MOT output, never imported by inference."""
import configparser
import csv
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tools.mft5_replay import cases_for
from tools.mft5_bank import G,DOC,PROTO,digest,PLAN
from tools.eval_mft26ir import run_trackeval
from tools.mft_report_matrix import audit

E=PLAN['evaluation']
FRAMES=dict(train=6814,dev=4834,test=15985)


def prepare_gt(split,seqs):
    root=Path(E['GT_root'])
    part='test' if split=='test' else 'train'
    for seq in seqs:
        folder=root/part/seq
        path=folder/'gt/gt.txt'
        assert digest(path)==PROTO['derived_gt_sha256'][part+'/'+seq]
        if split!='train':continue
        info=configparser.ConfigParser()
        info.read(folder/'seqinfo.ini')
        n=int(info['Sequence']['seqLength'])
        start=n*3//4
        assert start+1==json.loads((G/'bank/train'/(seq+'.json')).read_text())['first']
        dest=G/'tail_gt/train'/seq
        (dest/'gt').mkdir(parents=True,exist_ok=True)
        info['Sequence']['seqLength']=str(n-start)
        with (dest/'seqinfo.ini').open('w') as f:info.write(f)
        with (dest/'gt/gt.txt').open('w') as f:
            for line in path.read_text().splitlines():
                frame,rest=line.split(',',1)
                if int(frame)>start:f.write(f'{int(frame)-start},{rest}\n')
    return str(G/'tail_gt' if split=='train' else root),part


def score(args):
    out,name,gt,part,seqs,split=args
    for seq in seqs:
        p=out/name/'track_results'/(seq+'.txt')
        assert digest(p)==json.loads(p.with_suffix('.json').read_text())['sha']
    run_trackeval(str(out/name/'track_results'),gt,str(out/name),seqs,E['TrackEval_root'],data_split=part)
    return audit(out/name/'trackeval_output/pedestrian_detailed.csv',seqs,FRAMES[split])


def run(stage,split):
    out=G/stage/split
    names=cases_for(stage)
    seqs=PROTO['historical_test' if split=='test' else split]
    gt,part=prepare_gt(split,seqs)
    with ProcessPoolExecutor(5) as pool:
        rows=dict(zip(names,pool.map(score,[(out,n,gt,part,seqs,split) for n in names])))
    dest=DOC if split=='test' else DOC/(stage+'_'+split)
    (dest/'raw').mkdir(parents=True,exist_ok=True)
    with (dest/'metrics47.csv').open('w',newline='') as f:
        keys=list(next(iter(rows.values()))['COMBINED'])
        writer=csv.DictWriter(f,['model','seq']+keys,lineterminator='\n')
        writer.writeheader()
        for name,data in rows.items():
            shutil.copyfile(out/name/'trackeval_output/pedestrian_detailed.csv',dest/'raw'/(name+'.csv'))
            for seq,row in data.items():writer.writerow(dict(model=name,seq=seq,**row))
            print(name,*[round(data['COMBINED'][k],4) for k in ['HOTA','DetA','AssA','IDF1','IDSW']])
    (out/'scores.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':run(*sys.argv[1:])
