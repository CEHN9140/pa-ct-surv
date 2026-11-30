"""Shared morphology-group pathology/CT fusion, followed by patient pooling."""
import torch
from torch import nn


def scorer(dim, dropout):
    return nn.Sequential(nn.Linear(dim,128),nn.Tanh(),nn.Dropout(dropout),nn.Linear(128,1))


def pool(values, logits, valid):
    # Empty groups receive zero output, avoiding softmax over all -inf.
    weights=logits.squeeze(-1).masked_fill(~valid,-1e9).softmax(-1)*valid
    weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
    return (values*weights.unsqueeze(-1)).sum(-2)


class GroupTeacher(nn.Module):
    def __init__(self,input_dim,dropout=.25,feature_groups=None,**kwargs):
        super().__init__()
        if sorted(i for g in feature_groups.values() for i in g)!=list(range(input_dim)):
            raise ValueError('CT groups must partition features')
        self.feature_groups=feature_groups
        self.compression=nn.Sequential(nn.Linear(1024,512),nn.ReLU(),nn.Dropout(dropout))
        self.pa_score=scorer(512,dropout)
        self.pa_post=nn.Sequential(nn.Linear(512,256),nn.ReLU(),nn.Dropout(dropout))
        self.query=nn.Sequential(nn.Linear(512,256),nn.ReLU(),nn.Dropout(dropout))
        self.ct_encoders=nn.ModuleList([nn.Sequential(nn.Linear(len(g),256),nn.ReLU(),nn.Dropout(dropout)) for g in feature_groups.values()])
        for encoder in self.ct_encoders:
            nn.init.xavier_uniform_(encoder[0].weight);nn.init.zeros_(encoder[0].bias)
        self.cross=nn.MultiheadAttention(256,1,dropout=dropout,batch_first=True)
        self.ct_score=scorer(256,dropout)
        self.fusion=nn.Sequential(nn.Linear(512,256),nn.ReLU(),nn.Dropout(dropout))
        self.group_score=scorer(256,dropout)
        self.risk_head=nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Dropout(dropout),nn.Linear(128,1))

    def forward(self,ct,pa):
        if pa.ndim!=4 or pa.size(1)!=8 or pa.size(-1)!=1025 or pa.size(2)<1:
            raise ValueError('Expected [B,8,N,1025], last channel is validity mask')
        batch,count=pa.size(0),pa.size(2)
        valid=pa[...,1024]>0
        active=valid.any(-1)
        if not active.any(-1).all():raise ValueError('Empty patient')
        h=self.compression(pa[...,:1024])
        pathology=self.pa_post(pool(h,self.pa_score(h),valid))
        ct_tokens=torch.stack([enc(ct[:,idx]) for enc,idx in zip(self.ct_encoders,self.feature_groups.values())],1)
        q=self.query(h).reshape(batch*8,count,256)
        tokens=ct_tokens[:,None].expand(-1,8,-1,-1).reshape(batch*8,-1,256)
        guided,_=self.cross(q,tokens,tokens,need_weights=False)
        guided=guided.reshape(batch,8,count,256)
        ct_group=pool(guided,self.ct_score(guided),valid)
        fused=self.fusion(torch.cat([pathology,ct_group],-1))
        patient=pool(fused,self.group_score(fused),active)
        risk=self.risk_head(patient).squeeze(-1)
        # Main trainer interface; these placeholders have zero auxiliary coefficients.
        return risk,risk,risk
