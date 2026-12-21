import numpy as np
import pytest
from tools.mft_fish_tracker import FishTracker


def test_causal_admission_and_handoff():
    tracker = FishTracker()
    d = np.array([[10,10,40,50,.8],[100,100,140,150,.44]],np.float32)
    z = np.eye(2,96,dtype=np.float32)
    for f in range(1,4):
        rows = tracker.update('A',f,d,z)
        assert len(rows)==(2 if f==3 else 1)
    public = {r[2] for r in rows}
    d[1,4] = .8
    tracker.update('A',4,d,z)
    assert {r[2] for r in tracker.update('A',5,d,z)}==public
    with pytest.raises(ValueError):
        tracker.update('A',7,d,z)
    assert not tracker.update('B',1,d[:0],z[:0])


def test_unstable_shadow_not_admitted_and_main_unchanged():
    tracker = FishTracker()
    d = np.array([[10,10,40,50,.8],[100,100,140,150,.44]],np.float32)
    z = np.eye(3,96,dtype=np.float32)
    for f in range(1,6):
        rows = tracker.update('A',f,d,z[[0,1+f%2]])
        assert len(rows)==1 and rows[0][2]==1


def test_rerank_leaves_nonviable_outside_and_stable_single_edges_untouched():
    from types import SimpleNamespace
    tracker = FishTracker()
    tracker.reset('A')
    tracker.embedding = np.eye(3,96)
    tracker.templates = {1:(1,tracker.embedding[1])}
    tracks = [SimpleNamespace(track_id=1)]
    detections = [SimpleNamespace(observation=dict(proposal_index=i)) for i in range(3)]
    stable = np.array([[.6,.98,.99]])
    np.testing.assert_array_equal(stable,tracker.adjust(tracks,detections,stable,2,'primary'))
    old = np.array([[.6,.6,.99]])
    new = tracker.adjust(tracks,detections,old,2,'primary')
    assert new[0,1]<new[0,0] and new[0,2]==old[0,2]


def test_image_level_roll_and_missing():
    from tools.mft_fish_dev import encode,FishIdentity
    nets = {mode:FishIdentity().eval() for mode in ['ir','rgb','gray']}
    rng = np.random.default_rng(0)
    rgb = rng.integers(0,256,(128,128,3),np.uint8)
    ir = rgb[:,:,0]
    boxes = np.array([[10,10,40,60]])
    values = encode(nets,rgb,ir,boxes)
    np.testing.assert_array_equal(values['missing'],encode(nets,rgb,None,boxes)['missing'])
    assert not np.array_equal(values['roll'],values['ir'])
