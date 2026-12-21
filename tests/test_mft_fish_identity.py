import torch
import pytest
from yolox.models.mft_fish_identity import FishIdentity,modalities,retrieval_loss


def test_independent_current_frame_missing_and_gradient():
    torch.manual_seed(0)
    net = FishIdentity()
    crops = torch.rand(4,4,48,64)
    rgb,_ = modalities(crops,'missing')
    reference = net(rgb)[0]
    flat = net(rgb,torch.ones_like(rgb))[0]
    assert torch.equal(reference,flat)
    for mode in ('rgb','gray','ir'):
        embedding,alpha = net(*modalities(crops,mode))
        assert (alpha>0).all() and (alpha<1).all()
        assert not torch.equal(reference,embedding)
    retrieval_loss(embedding,reference,.08).backward()
    for branch in (net.appearance,net.structure,net.reliability):
        assert next(branch.parameters()).grad.abs().sum()>0
    crops[1:].zero_()
    assert torch.equal(embedding[0],net(*modalities(crops,'ir'))[0][0])
    with pytest.raises(ValueError):
        modalities(crops,'roll')
    with pytest.raises(ValueError):
        modalities(crops[:,:3],'ir')


def test_pairs_require_competitors_and_same_identity():
    from tools.train_mft_fish_identity import pairs
    groups = pairs([1,1,9,9,17],[1,2,2,1,2])
    assert len(groups)==1 and groups[0].tolist()==[[0,3],[1,2]]
    with pytest.raises(ValueError):
        pairs([1,1],[1,1])
