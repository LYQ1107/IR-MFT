"""RGB-local uncertainty gating of an S+C branch, with no added parameters."""
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def degradation_gate(rgb, probability, valid, use_contrast=True):
    """Compare local RMS variation to the same frame's valid spatial average."""
    if probability.shape != rgb[:, :1].shape:
        raise ValueError('Expected one probability per RGB cell')
    shape = rgb.shape[-2:]
    mask = (F.adaptive_avg_pool2d(valid.float(), shape) >= .5).float()
    def pool(x):
        return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    mass = pool(mask).clamp_min(1e-6)
    x = rgb.float()*mask
    mean = pool(x)/mass
    variance = pool(x.square().mean(1,keepdim=True))/mass - mean.square().mean(1,keepdim=True)
    rms = variance.clamp_min(0).sqrt()
    average = (rms*mask).sum((2,3),keepdim=True)/mask.sum((2,3),keepdim=True).clamp_min(1)
    weak = (1-rms/average.clamp_min(1e-6)).clamp(0,1)
    p = probability.float().clamp(0,1)
    uncertainty = 4*p*(1-p)
    # A confident peak protects its immediate receptive neighbourhood.
    clear = F.max_pool2d(p,3,1,1) >= .7
    if not use_contrast:
        return mask*(~clear)*uncertainty
    return mask*(~clear)*(uncertainty + (1-uncertainty)*weak)


class LocalContrast(nn.Module):
    """Use the same RGB-only gate for aligned and displaced responses."""
    def __init__(self, branch, use_contrast=True):
        super().__init__()
        if branch.components != '110':
            raise ValueError('Expected S+C without global R')
        self.branch = branch
        self.use_contrast = use_contrast
        self.centered = True

    def forward(self, rgb, auxiliary, teacher_scores, query, key, query_valid, key_valid,
                availability=True, null=False):
        if availability is False:
            return tuple(rgb)
        outputs = self.branch(rgb, auxiliary, teacher_scores, query, key, query_valid,
                              key_valid, availability, null)
        result = []
        for x,y,p in zip(rgb,outputs,teacher_scores):
            g = degradation_gate(x,p,query_valid,self.use_contrast)
            result.append((x.float()+g*(y.float()-x.float())).to(x.dtype))
        return tuple(result)
