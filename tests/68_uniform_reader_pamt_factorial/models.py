"""Identical fusion backbone, fixed uniform attention from training start."""
import importlib.util
from pathlib import Path
import torch
from torch.nn import functional as F
SOURCE=Path(__file__).resolve().parents[1]/'64_cross_fusion_pooling/models.py'
spec=importlib.util.spec_from_file_location('test64_fusion_models',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
FusionPoolingTeacher=module.FusionPoolingTeacher
from loss.pamt_alignment import pamt_alignment_loss


def uniform_readout(mha,queries,tokens):
    d=mha.embed_dim
    v=F.linear(tokens,mha.in_proj_weight[2*d:],mha.in_proj_bias[2*d:])
    # Preserve the original attention-weight dropout location, not dropout on pooled V.
    a=queries.new_full((len(queries),queries.size(1),tokens.size(1)),1/tokens.size(1))
    a=F.dropout(a,p=mha.dropout,training=mha.training)
    return mha.out_proj(a@v)


class UniformReaderTeacher(FusionPoolingTeacher):
    def __init__(self,input_dim,feature_groups,alignment_topk=4,reader_mode='uniform',dropout=.25):
        if reader_mode not in ('uniform','cross'):raise ValueError(reader_mode)
        super().__init__(input_dim,feature_groups,'token_concat','max',dropout)
        self.reader_mode=reader_mode;self.alignment_topk=alignment_topk

    def forward(self,ct,pa):
        if pa.ndim!=3 or pa.shape[1:]!=(25,1280) or ct.ndim!=2 or len(ct)!=len(pa):
            raise ValueError('Require aligned CT and [B,25,1280] pathology')
        q=self.pa_projection(self.pa_branch.compression(pa))
        c=torch.stack([e(ct[:,idx]) for e,idx in zip(self.ct_encoders,self.feature_groups.values())],dim=1)
        h=uniform_readout(self.coattn,q,c) if self.reader_mode=='uniform' else self.coattn(q,c,c,need_weights=False)[0]
        feature=self.pool(self.token_fusion(torch.cat([q,h],dim=-1)))
        risk=self.risk_head(feature).squeeze(-1);zero=torch.zeros_like(risk)
        return risk,zero,zero,pamt_alignment_loss(q,c,topk=self.alignment_topk)
