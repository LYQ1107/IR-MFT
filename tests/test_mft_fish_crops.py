import numpy as np
import pytest
from tools.mft_fish_crops import crop,prepare


def test_crop_registration_and_missing():
    ir = np.random.default_rng(0).integers(0,256,(90,110),np.uint8)
    bgr = np.stack([ir*0,ir*0,ir],2)
    boxes = [[0,-4,22,18],[50,55,100,80]]
    full = crop(bgr,ir,boxes)
    assert full.shape==(2,48,64,4)
    np.testing.assert_array_equal(full[:,:,:,0],full[:,:,:,3])
    np.testing.assert_array_equal(crop(bgr,None,boxes),full[:,:,:,:3])
    assert len(crop(bgr,None,[]))==0
    with pytest.raises(ValueError):
        prepare('BT-005',True)
    with pytest.raises(ValueError):
        prepare('SN-009',True)
