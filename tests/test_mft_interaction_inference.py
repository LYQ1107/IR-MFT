import pytest
from tools.mft_interaction_inference import specification,window,PROTO


def test_reject_test_and_use_forward_tail():
    with pytest.raises(ValueError):
        window('BT-002','test',True)
    assert sum(len(window(s,'dev',False)) for s in PROTO['dev'])==4834
    assert sum(len(window(s,'train',False)) for s in PROTO['train'])==5451
    assert window('MSK-002','train',True)==range(1404,1412)


def test_registered_pairs():
    rows = specification()['models'][1:]
    assert len({row['id'] for row in rows})==15
    for cue in ('ir','rgb','gray'):
        assert {row['components'] for row in rows if row['cue']==cue}=={'111','101','110'}
    assert all(row['epoch']==72 for row in rows)
