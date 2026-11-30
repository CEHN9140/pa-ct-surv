"""Independent PA/CT risks with optional zero-initialized cross-modal correction."""
import torch
from torch import nn
from model.build import Pa_Model
from model.radiomics import DeepSurv


class JointTeacher(nn.Module):
    def __init__(self,input_dim,feature_groups,dropout=.25,residual=False,**kwargs):
        super().__init__()
        self.pa_branch=Pa_Model('abmil',feature_dim=1280,abmil_dropout=dropout,l2_normalize=False)
        self.ct_branch=DeepSurv(input_dim,dropout)
        self.feature_groups=feature_groups;self.residual=residual
        # Instantiate identical cross parameters for fixed-average and residual arms.
        self.ct_tokens=nn.ModuleList([nn.Linear(len(idx),256) for idx in feature_groups.values()])
        self.query=nn.Linear(512,256);self.cross=nn.MultiheadAttention(256,1,dropout=dropout,batch_first=True)
        self.pool=nn.Sequential(nn.Linear(256,128),nn.Tanh(),nn.Linear(128,1))
        self.delta=nn.Sequential(nn.Linear(512,128),nn.ReLU(),nn.Dropout(dropout),nn.Linear(128,1))
        nn.init.zeros_(self.delta[-1].weight);nn.init.zeros_(self.delta[-1].bias)
        self.register_buffer('pa_mean',torch.tensor(0.));self.register_buffer('pa_sd',torch.tensor(1.))
        self.register_buffer('ct_mean',torch.tensor(0.));self.register_buffer('ct_sd',torch.tensor(1.))
    def forward(self,ct,pa):
        rp,fp,_,h=self.pa_branch.mil(pa,return_patch_features=True)
        rc=self.ct_branch(ct)
        risk=.5*((rp-self.pa_mean)/self.pa_sd+(rc-self.ct_mean)/self.ct_sd)
        if self.residual:
            tokens=torch.stack([layer(ct[:,idx]).relu() for layer,idx in zip(self.ct_tokens,self.feature_groups.values())],1)
            z,_=self.cross(self.query(h),tokens,tokens,need_weights=False)
            pooled=(z*self.pool(z).softmax(1)).sum(1)
            risk=risk+self.delta(torch.cat([fp,pooled],-1)).squeeze(-1)
        return risk,rc,rp


def gradient_cos(a,b):
    aa=[x.detach().reshape(-1) for x in a if x is not None]
    bb=[x.detach().reshape(-1) for x in b if x is not None]
    x=torch.cat(aa);y=torch.cat(bb)
    denom=x.norm()*y.norm()
    return float((x@y/denom).cpu()) if float(denom)>1e-15 else float('nan')
