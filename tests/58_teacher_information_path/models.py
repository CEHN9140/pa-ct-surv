"""Matched full-vector, token-mean and query-guided teacher CT paths."""
import torch
from torch import nn
from torch.nn import functional as F
from model.radiomics import RadiomicsTeacher


def value_readout(mha,tokens):
    d=mha.embed_dim
    bias=None if mha.in_proj_bias is None else mha.in_proj_bias[2*d:]
    v=F.linear(tokens,mha.in_proj_weight[2*d:],bias)
    return mha.out_proj(v)


def uniform_forward(mha):
    def forward(query,key,value,need_weights=True,**kwargs):
        if mha.training:raise RuntimeError('Uniform replacement is a frozen eval intervention')
        pooled=value_readout(mha,value).mean(dim=1,keepdim=True)
        guided=pooled.expand(-1,query.shape[1],-1)
        weights=torch.full((len(query),query.shape[1],key.shape[1]),1/key.shape[1],
                           device=query.device,dtype=query.dtype) if need_weights else None
        return guided,weights
    return forward


class MatchedTeacher(RadiomicsTeacher):
    def __init__(self,input_dim,variant,**kwargs):
        if variant not in ['A','B','C','D']:raise ValueError(variant)
        kwargs.setdefault('fusion_type','crossattention')
        if variant=='D':kwargs.setdefault('alignment_topk',2)
        super().__init__(input_dim,**kwargs)
        self.variant=variant
        if variant in ['A','B'] and self.alignment_topk is not None:
            raise ValueError('A/B have fused Cox only')
        if variant=='A':
            # Construct after shared modules without shifting their seeded initialization.
            with torch.random.fork_rng(devices=[]):
                self.full_encoder=nn.Sequential(nn.Linear(input_dim,256),nn.ReLU(),nn.Dropout(.25))
                nn.init.xavier_uniform_(self.full_encoder[0].weight)
                nn.init.zeros_(self.full_encoder[0].bias)

    def forward(self,ct,pa,return_attention=False):
        if self.variant in ['C','D']:return super().forward(ct,pa,return_attention)
        if self.training and return_attention:raise ValueError('Attention diagnostics are eval only')
        risk_pa,feature_pa,_=self.pa_branch(pa)
        tokens=self.full_encoder(ct).unsqueeze(1) if self.variant=='A' else torch.stack([
            encoder(ct[:,indices]) for encoder,indices in zip(self.ct_encoders,self.feature_groups.values())],dim=1)
        feature_ct=value_readout(self.coattn,tokens).mean(1)
        risk=self.fusion(feature_ct,feature_pa)
        # Auxiliary risk heads are diagnostic only, both Cox coefficients remain zero.
        return risk,self.ct_risk(tokens.mean(1)).squeeze(-1),risk_pa
