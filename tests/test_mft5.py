import builtins
from pathlib import Path
import numpy as np
from tools.mft5_tracker import Pipeline,DEFAULT,Publisher
from tools.eval_mft26ir import write_sequence_results


def run(length,change=False,**options):
    pipe=Pipeline(dict(DEFAULT,**options))
    rows=[]
    states=[]
    for f in range(1,length+1):
        d=np.array([[10,10,50,40,.95],[100,100,130,120,.48]],np.float32)
        if f>=8:d[1,4]=.91
        if change and f>6:d[:,0:4]+=300
        z=np.eye(2,dtype=np.float32)
        value=pipe.step('synthetic',f,d,z)
        rows.extend(value)
        states.append([(t.track_id,t.mean.copy(),t.covariance.copy(),t.rgb) for t in pipe.link.inner.core.tracked_stracks])
    return rows,states


def test_prefix_and_protection(tmp_path):
    a,state=run(12)
    b,_=run(12,True)
    c,baseline=run(12,peripheral=False)
    for name,rows in [('a',a),('b',b)]:
        write_sequence_results(str(tmp_path/name),[r for r in rows if r[0]<=6])
    assert (tmp_path/'a').read_bytes()==(tmp_path/'b').read_bytes()
    assert len(a)>len(c)
    for x,y in zip(state,baseline):
        assert len(x)==len(y)
        for u,v in zip(x,y):
            for i,j in zip(u,v):np.testing.assert_equal(i,j)
    for f,box,k,score in c:
        same=[r for r in a if r[0]==f and np.array_equal(r[1],box) and r[3]==score]
        assert len(same)==1
        if k==1:assert same[0][2]==k
    assert all(len({r[2] for r in a if r[0]==f})==len([r for r in a if r[0]==f]) for f in range(1,13))


def test_no_label_access(monkeypatch):
    def guard(original):
        def checked(path,*args,**kwargs):
            assert '/gt/' not in str(path).lower()
            return original(path,*args,**kwargs)
        return checked
    monkeypatch.setattr(Path,'open',guard(Path.open))
    monkeypatch.setattr(builtins,'open',guard(builtins.open))
    run(12)


def test_reuse_and_conflict():
    p=Publisher(DEFAULT,.13)
    b=np.array([0,0,20,20])
    z=np.array([1.,0.])
    p.recent[1]=(3,b,z)
    assert p.match(4,b,z,set())==1
    assert p.match(4,b,z,{1}) is None
    assert p.match(4,b+100,z,set()) is None
    assert p.match(16,b,z,set()) is None
    p.recent[2]=(3,b,z)
    assert p.match(4,b,z,set()) is None


def test_missing_rgb_and_fallback(tmp_path):
    from tools.mft5_tracker import matrix
    from tools.mft5_replay import track
    n=10
    x=np.array([[5,6,30,40,.96,0],[80,80,120,100,.44,1]],np.float32)
    offsets=np.arange(n+1)*2
    a=dict(base=np.tile(x,(n,1)),missing=np.tile(x,(n,1)),frames=np.arange(n),
           archive=np.tile(np.eye(2),(n,1)),base_idx=offsets,missing_idx=offsets,archive_idx=offsets)
    def mot(name):
        rows,_=track(a,'A',matrix(DEFAULT)[name])
        path=tmp_path/name
        write_sequence_results(str(path),rows)
        return path.read_bytes()
    assert mot('Ours_missing')==mot('Ours_base')
    assert mot('missing_ByteTrack')==mot('ByteTrack')
    assert mot('Ours_missing')!=mot('ByteTrack')
