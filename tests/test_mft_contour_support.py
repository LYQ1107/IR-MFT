import numpy as np
from tools.mft_contour_support import views,support


def test_one_sided_step_and_foreground():
    p = np.zeros((3,24,24),np.float32)
    p[1,:,12:] = 100
    p[2,7:17,7:17] = 100
    flat,step,blob = support(p)
    assert flat==step==0 and blob>0


def test_roll_and_missing_actual_images():
    bgr = np.zeros((96,96,3),np.uint8)
    ir = np.zeros(bgr.shape[:2],np.uint8)
    ir[43:53,43:53] = 180
    boxes = np.array([[40,40,56,56]])
    out = views(bgr,ir,boxes)
    assert out['paired'][0]>out['roll'][0]
    for k in ['missing','repeat','gray']:
        np.testing.assert_array_equal(out['rgb'],out[k])
    np.testing.assert_array_equal(out['rgb'],views(bgr,None,boxes)['paired'])
    assert views(bgr,ir,boxes[:0])['paired'].shape==(0,)
