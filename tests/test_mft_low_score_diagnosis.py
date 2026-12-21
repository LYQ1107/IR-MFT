import numpy as np
from tools.mft_low_score_diagnosis import measure


def test_unique_gain_and_strict_boundaries():
    gt = np.array([[0,0,10,10],[20,20,30,30]])
    boxes = np.vstack([gt,gt,gt,gt[0]+60])
    rows = measure(boxes,np.array([.7,.1,.3,.6,.4,.8,.2],np.float32),gt)
    assert (rows['low'],rows['matched'],rows['duplicates'],rows['unmatched'])==(4,2,1,1)
    assert rows['additional']==0
    assert measure(boxes[:2],np.array([.8,.3]),gt)['additional']==1


def test_empty_scene_and_no_detections():
    empty = np.empty((0,4))
    assert measure(empty,np.empty(0),empty)['additional']==0
    assert measure(np.array([[0,0,10,10]]),np.array([.5]),empty)['unmatched']==1


def test_coverage_distinct_from_one_to_one():
    from tools.mft_low_score_diagnosis import coverage
    gt = np.array([[0,0,10,10],[1,1,11,11]])
    frame = np.array([[0,0,10,10,.3]])
    assert coverage(frame,gt).sum()==2
    assert measure(frame[:,:4],frame[:,4],gt)['matched']==1


def test_protocol_distractor_removes_only_matched_detection():
    from tools.mft_low_score_diagnosis import keep_candidates
    labels = np.array([[1,1,0,0,10,10,1,1,1],[1,2,20,20,30,30,1,8,1]])
    det = np.array([[0,0,10,10,.6],[20,20,30,30,.3],[50,50,60,60,.7]])
    assert keep_candidates(det,labels).tolist()==[True,False,True]
