import torch
from yolox.models.mft_local_contrast import LocalContrast, degradation_gate
from yolox.models.structural_factorial_repair import StructuralFactorial


def test_local_weakness_high_confidence_and_invalid_regions():
    x = torch.ones(1,4,9,9)
    x[:,:,::2,5:] = 0
    p = torch.zeros_like(x[:,:1])
    ok = torch.ones_like(p,dtype=torch.bool)
    g = degradation_gate(x,p,ok)
    assert g[0,0,3,1] > g[0,0,3,6]
    p[...,3,1] = .75
    assert degradation_gate(x,p,ok)[...,2:5,:3].sum()==0
    assert not degradation_gate(x,p,~ok).any()


def test_causal_missing_and_trainable():
    torch.manual_seed(0)
    base = StructuralFactorial(channels=(4,),latent=2,radius=1,components='110')
    torch.nn.init.normal_(base.levels[0].output.weight)
    model = LocalContrast(base)
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in base.parameters())
    x,y = torch.randn(2,2,4,8,8)
    p = torch.full_like(x[:,:1],.35)
    q = torch.rand_like(x)
    ok = torch.ones_like(p,dtype=torch.bool)
    assert torch.equal(model([x],None,[p],None,None,None,None,False)[0],x)
    args = ([x],[y],[p],q,q,ok,ok)
    full = model(*args)[0]
    null = model(*args,null=True)[0]
    assert not torch.equal(full,null)
    (full-null).square().sum().backward()
    assert base.levels[0].output.weight.grad.abs().sum()>0
    for shifted in (True,False):
        mixed = model(*args,availability=torch.tensor([True,False]),null=shifted)[0]
        assert torch.equal(mixed[1],x[1])
    x[1].fill_(100)
    y[1].zero_()
    assert torch.equal(full[0],model(*args)[0][0])


def test_uncertainty_only_has_identical_budget_and_ablates_local_term():
    branch = StructuralFactorial(channels=(4,),latent=2,radius=1,components='110')
    ablation = LocalContrast(branch,use_contrast=False)
    regular = LocalContrast(branch)
    assert ablation.state_dict().keys()==regular.state_dict().keys()
    x = torch.ones(1,4,5,5)
    p = torch.zeros_like(x[:,:1])
    valid = torch.ones_like(p,dtype=torch.bool)
    assert not degradation_gate(x,p,valid,False).any()
    assert degradation_gate(x,p,valid).all()
