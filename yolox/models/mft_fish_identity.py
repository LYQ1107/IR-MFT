"""Asymmetric contour-assisted retrieval from current fish crops."""
import torch
from torch import nn
from torch.nn import functional as F


def encoder():
    layers = []
    channels = 3
    for width in [24,48,64,96]:
        layers.extend([nn.Conv2d(channels,width,3,2,1,bias=False),
                       nn.GroupNorm(8,width),nn.SiLU()])
        channels = width
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(384,96))


class FishIdentity(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance = encoder()
        self.structure = encoder()
        self.reliability = nn.Sequential(nn.Linear(96*3,32),nn.SiLU(),nn.Linear(32,1),nn.Sigmoid())

    def forward(self,rgb,auxiliary=None):
        """RGB and auxiliary are float NCHW in [0,1]. Roll before cropping."""
        primary = F.normalize(self.appearance((rgb-.5)*2))
        if auxiliary is None:
            return primary, primary.new_zeros(len(primary),1)
        if auxiliary.shape != rgb.shape:
            raise ValueError('Require equal crop shapes')
        # Center-surround high-pass for structure, suppress flat or saturated views.
        blur = F.avg_pool2d(auxiliary,7,1,3,count_include_pad=False)
        edges = auxiliary-blur
        structure = F.normalize(self.structure(edges*5))
        weight = self.reliability(torch.cat([primary,structure,primary*structure],1))
        energy = edges.square().mean((1,2,3)).sqrt().unsqueeze(1)
        contrast = rgb.std((1,2,3),unbiased=False).unsqueeze(1)
        weak = .1/(.1+contrast)
        alpha = weight*weak*energy/(energy+.02)
        mixed = F.normalize(primary+alpha*structure)
        return torch.where(alpha>0,mixed,primary),alpha


def modalities(crops,mode):
    rgb = crops[:,:3]
    if mode=='missing':
        return rgb,None
    if mode=='rgb':
        return rgb,rgb
    if mode=='gray':
        y = (rgb*rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
    elif mode=='ir' and crops.shape[1]==4:
        y = crops[:,3:4]
    else:
        raise ValueError('IR interventions require real images')
    return rgb,y.expand_as(rgb)


def retrieval_loss(a,b,temperature):
    if a.shape!=b.shape or len(a)<2:
        raise ValueError('Distinct concurrent competing identities required')
    logits = a@b.T/temperature
    labels = torch.arange(len(a),device=a.device)
    return (F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))*.5
