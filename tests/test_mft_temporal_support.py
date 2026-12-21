import numpy as np
import pytest
from tools.mft_temporal_support import support,TemporalSupport,C


def test_no_nearby_evidence_transfer():
    d = np.array([[10,10,40,40,.4]],np.float32)
    assert support(d,d)[0]==False
    assert support(d,d+[0,0,0,0,.1])[0]
    assert not support(d,d+[1,0,0,0,.1])[0]


def test_two_votes_and_exact_missing():
    engine = TemporalSupport()
    d = np.array([[10,10,40,40,.8],[100,100,150,150,.45]],np.float32)
    for f in [1,2,3]:
        packet = {k:d.copy() for k in C['frontends']}
        if f!=2:
            packet['ir'][1,4] += .02
        out = engine.update('A',f,d,packet)
        assert len(out['base'])==len(out['missing'])==len(out['gray'])==1
        assert len(out['ir'])==(2 if f==3 else 1)
    with pytest.raises(ValueError):
        engine.update('A',5,d,packet)


def test_local_geometry_gate_and_missing():
    from tools.mft_local_joint import local_evidence
    ref = np.array([[10,10,40,40,.8],[100,100,150,150,.45]],np.float32)
    d = ref.copy()
    d[1,4] += .01
    assert local_evidence(d,ref).tolist()==[False,True]
    assert not local_evidence(ref,ref).any()
    assert not local_evidence(d,ref[:1]).any()
    engine = TemporalSupport(['base','ir'])
    for f in range(1,4):
        out = engine.update('A',f,d,{},positive=dict(ir=local_evidence(d,ref)))
    assert len(out['ir'])==2 and len(out['base'])==1
