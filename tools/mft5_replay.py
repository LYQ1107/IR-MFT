"""Replay label-free immutable banks. Test is fail-closed without the registered commit."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tools.eval_mft26ir import write_sequence_results
from tools.mft5_bank import G,DOC,PROTO,OUT,digest,check
from tools.mft5_tracker import Pipeline,CANDIDATES,matrix


def cases_for(stage):
    if stage=='selection':return CANDIDATES
    if stage=='validation':return matrix(json.loads((G/'selection.json').read_text())['selected'])
    assert stage in ['test','repeat']
    return check()['cases']


def read(split,seq,prefix):
    folder=G/('prefix' if prefix else 'bank')/split
    path=folder/(seq+'.npz')
    meta=json.loads(path.with_suffix('.json').read_text())
    assert digest(path)==meta['sha'] and not meta['gt']
    with np.load(path) as z:
        a={k:z[k] for k in z.files}
    assert np.array_equal(a['frames'],np.arange(meta['first'],meta['last']+1))
    return a


def track(a,seq,config):
    engine=Pipeline(config)
    v,e=config['view'],config['encoder']
    rows=[]
    for j in range(len(a['frames'])):
        data=a[v][slice(*a[v+'_idx'][j:j+2])]
        vectors=a[e][slice(*a[e+'_idx'][j:j+2])]
        z=vectors[data[:,5].astype(int)]
        rows.extend(engine.step(seq,j+1,data[:,:5].copy(),z))
    stats=dict(engine.publisher.stats,links=engine.link.statistics['identity_links'])
    return rows,stats


def job(args):
    split,stage,seq,subset=args
    out=G/stage/split
    short=read(split,seq,True)
    bank=read(split,seq,False)
    for name,config in subset:
        prefix,_=track(short,seq,config)
        rows,stats=track(bank,seq,config)
        assert len(prefix)==sum(r[0]<=8 for r in rows)
        for old,new in zip(prefix,rows):
            for x,y in zip(old,new):np.testing.assert_array_equal(x,y)
        path=out/name/'track_results'/(seq+'.txt')
        write_sequence_results(str(path),rows)
        sha=digest(path)
        if split!='train' and name in ('ByteTrack','SC'):
            old=OUT/'matrix'/split/('RGB' if name=='ByteTrack' else 'SC_IR')/'track_results'/path.name
            assert sha==digest(old),(name,seq)
        path.with_suffix('.json').write_text(json.dumps(dict(stats,sha=sha,prefix=True,frames=len(bank['frames']))))
        print(split,seq,name,stats,flush=True)


def run(stage,split,only=None):
    assert (stage in ['selection','validation'] and split in ['train','dev']) or (stage in ['test','repeat'] and split=='test')
    cases=cases_for(stage)
    seqs=PROTO['historical_test' if split=='test' else split]
    assert not only or only in seqs
    jobs=[]
    for seq in [only] if only else seqs:
        items=list(cases.items())
        for i in range(0,len(items),2):jobs.append((split,stage,seq,items[i:i+2]))
    with ProcessPoolExecutor(8) as pool:list(pool.map(job,jobs))
    if stage!='selection':
        for seq in [only] if only else seqs:
            def mot(key):return (G/stage/split/key/'track_results'/(seq+'.txt')).read_bytes()
            assert mot('Ours_missing')==mot('Ours_base') and mot('ByteTrack')==mot('missing_ByteTrack')


if __name__=='__main__':run(*sys.argv[1:])
