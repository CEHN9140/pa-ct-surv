"""Matched additive risks with an optional fixed rank-four bilinear term."""
import torch
from torch import nn
from model.abmil_cox import ABMIL
from model.radiomics import DeepSurv


class InteractionTeacher(nn.Module):
    def __init__(self,input_dim=413,variant='additive',dropout=.25,rank=4):
        super().__init__()
        if variant not in ['additive','interaction'] or rank!=4:raise ValueError('Predefined two arms and R=4 only')
        self.variant=variant
        self.pa_branch=ABMIL(in_dim=1280,dropout=dropout)
        self.ct_branch=DeepSurv(input_dim,dropout)
        # Both arms instantiate factors to match common state/RNG. Additive does not use them.
        self.pa_factor=nn.Linear(256,rank,bias=False)
        self.ct_factor=nn.Linear(64,rank,bias=False)
        # Small, nonzero initialization lets both factors receive first-step gradients.
        nn.init.normal_(self.pa_factor.weight,std=.01)
        nn.init.normal_(self.ct_factor.weight,std=.01)

    def components(self,ct,pa):
        rp,zp,_=self.pa_branch(pa)
        zc=self.ct_branch.risk_head[:-1](ct)
        rc=self.ct_branch.risk_head[-1](zc).squeeze(-1)
        interaction=(self.pa_factor(zp)*self.ct_factor(zc)).sum(-1)
        return rp,rc,interaction

    def forward(self,ct,pa):
        rp,rc,interaction=self.components(ct,pa)
        risk=rp+rc
        if self.variant=='interaction':risk=risk+interaction
        return risk,rc,rp
