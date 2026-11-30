"""EE-only ranking auxiliary objective and jointly trained patient risk gating."""
import torch
from torch import nn
from torch.nn import functional as F
from model.radiomics import RadiomicsTeacher


def ee_rank(risk,time,event):
    r=risk.reshape(-1);t=time.reshape(-1);e=event.reshape(-1).bool()
    mask=e[:,None]&e[None,:]&(t[:,None]<t[None,:])
    if not mask.any():return r.sum()*0
    return F.softplus((r[None,:]-r[:,None])[mask]).mean()


class AdaptiveTeacher(RadiomicsTeacher):
    def __init__(self,*args,adaptive=True,**kwargs):
        super().__init__(*args,**kwargs)
        if self.fusion_type!='crossattention' or self.alignment_topk is not None:raise ValueError('Crossattention, Cox-only control required')
        del self.fusion
        self.adaptive=adaptive
        self.gate=nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Dropout(.25),nn.Linear(64,1))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
        self.last_gate=None
    def forward(self,ct,pa):
        risk_pa,feature_pa,_,patches=self.pa_branch(pa,return_patch_features=True)
        tokens=torch.stack([enc(ct[:,idx]) for enc,idx in zip(self.ct_encoders,self.feature_groups.values())],1)
        guided,_=self.coattn(self.pa_projection(patches),tokens,tokens,need_weights=False)
        pooled=(guided*self.cross_pool(guided).softmax(1)).sum(1)
        risk_ct=self.ct_risk(pooled).squeeze(-1)
        proposed=self.gate(torch.cat([feature_pa,pooled],-1)).squeeze(-1).sigmoid()
        gate=proposed if self.adaptive else torch.full_like(proposed,.5)
        self.last_gate=gate.detach()
        return (1-gate)*risk_pa+gate*risk_ct,risk_ct,risk_pa
