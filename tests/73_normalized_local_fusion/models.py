"""Normalize only new low-rank branch; use small nonzero output initialization."""
import importlib.util
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
SOURCE=Path(__file__).resolve().parents[1]/'65_token_concat_max_pamt/models.py'
spec=importlib.util.spec_from_file_location('pamt65local72',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
TokenConcatMaxPAMT=module.TokenConcatMaxPAMT
pamt_alignment_loss=module.pamt_alignment_loss

class NormalizedLocalTeacher(TokenConcatMaxPAMT):
    def __init__(self,input_dim,feature_groups,alignment_topk=4,mode='multiplicative',rank=16,dropout=.25):
        if mode not in ('baseline','additive','multiplicative') or rank!=16:raise ValueError((mode,rank))
        super().__init__(input_dim,feature_groups,alignment_topk,dropout)
        self.mode=mode;self.rank=rank
        if mode!='baseline':
            # Preserve baseline initialization and subsequent CPU/dropout RNG.
            with torch.random.fork_rng(devices=[]):
                self.up=nn.Linear(256,rank,bias=False)
                self.uc=nn.Linear(256,rank,bias=False)
                self.wo=nn.Linear(rank,256,bias=False)
                nn.init.xavier_uniform_(self.up.weight);nn.init.xavier_uniform_(self.uc.weight)
                nn.init.normal_(self.wo.weight,mean=0.,std=.001)

    def local_delta(self,q,h):
        if self.mode=='baseline':return torch.zeros_like(q)
        p=F.layer_norm(self.up(q),(self.rank,),eps=1e-5)
        c=F.layer_norm(self.uc(h),(self.rank,),eps=1e-5)
        return self.wo(p+c if self.mode=='additive' else p*c)

    def encode(self,ct,pa):
        if pa.ndim!=3 or pa.shape[1:]!=(25,1280) or ct.ndim!=2 or len(ct)!=len(pa):
            raise ValueError('Require aligned CT and [B,25,1280] pathology')
        q=self.pa_projection(self.pa_branch.compression(pa))
        t=torch.stack([enc(ct[:,idx]) for enc,idx in zip(self.ct_encoders,self.feature_groups.values())],dim=1)
        h=self.coattn(q,t,t,need_weights=False)[0]
        base=self.token_fusion[0](torch.cat([q,h],dim=-1))
        delta=self.local_delta(q,h)
        return q,t,h,base,delta

    def forward(self,ct,pa):
        q,t,h,base,delta=self.encode(ct,pa)
        feature=self.pool(self.token_fusion[2](self.token_fusion[1](base+delta)))
        risk=self.risk_head(feature).squeeze(-1);zero=torch.zeros_like(risk)
        return risk,zero,zero,pamt_alignment_loss(q,t,topk=self.alignment_topk)
