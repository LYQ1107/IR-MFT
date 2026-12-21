import numpy as np
import pytest
from tools.mft_final_matrix import CASES,Combined,NAMES,votes


def test_combined_causal_and_fallback():
    assert len(CASES)==30
    d = np.array([[10,10,40,40,.8],[100,100,150,150,.45]],np.float32)
    packet = {k:d.copy() for k in NAMES}
    packet['ir'][1,4] += .02
    assert not votes(d,d,d).any()
    features = {(det,m):np.eye(2,96,dtype=np.float32) for det,_,m,_,_ in CASES.values() if m}
    engines = {k:Combined(v) for k,v in CASES.items()}
    for f in [1,2,3]:
        out = {k:e.step('A',f,packet,features) for k,e in engines.items()}
        assert len(out['Full_missing'])==len(out['RGB'])==1
        assert len(out['Full'])==(2 if f==3 else 1)
    with pytest.raises(ValueError):
        engines['Full'].step('A',5,packet,features)
