"""Controlled variants of the Boundary-aware Pyramid Mamba decoder."""
import torch
from torch import nn

from .decoder import PositionComparison


class Add(nn.Module):
    def forward(self,skip,decoded):
        return decoded+skip

class Concat(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Conv2d(256,128,1)

    def forward(self,skip,decoded):
        return self.project(torch.cat([decoded,skip],1))

class ParallelASPP(nn.Module):
    def __init__(self,cascade):
        super().__init__()
        self.reduce,self.stages,self.merge=cascade.reduce,cascade.stages,cascade.merge

    def forward(self,x):
        base=self.reduce(x)
        return x+self.merge(torch.cat([base]+[op(base) for op in self.stages],1))

class SpatialConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.op=nn.Conv2d(128,128,3,padding=1)

    def forward(self,tokens):
        b,n,c=tokens.shape
        side=int(n**0.5)
        x=tokens.transpose(1,2).reshape(b,c,side,side)
        return self.op(x).flatten(2).transpose(1,2)

class NoMixer(PositionComparison):
    def forward(self,image):
        x0,x1,x2,x3=[t.permute(0,3,1,2) for t in self.backbone(image)]
        decoded=self._decode(self.bottleneck(self._pyramid_attention(x3)),x2,x1,x0)
        return self.upsample(self.classifier(decoded),image.shape[-2:])

def ablation(backbone,key):
    # Construct shared layers in identical order for all skip variants.
    if key=="B5":
        return PositionComparison("aspp_end_pfm",backbone,1024,6)
    if key in ("B3","B4"):
        net=PositionComparison("skip_fusion_pfm",backbone,1024,6)
        net.mixer=SpatialConv() if key=="B3" else nn.TransformerEncoderLayer(
            128,4,dim_feedforward=256,dropout=0.,activation="gelu",batch_first=True)
        return net
    assert key in ("A0","A1","A2","B1","B2")
    net=NoMixer("skip_fusion_pfm",backbone,1024,6)
    del net.align_skips,net.token_norm,net.mixer
    if key=="A0":
        net.bottleneck=nn.Identity()
    if key=="B1":
        net.bottleneck=ParallelASPP(net.bottleneck)
    if key in ("A0","A1","B1"):
        net.boundary_fusion=Add()
    if key=="B2":
        net.boundary_fusion=Concat()
    return net
