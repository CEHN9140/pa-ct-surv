"""Three fusion orders x three permutation-invariant token readouts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from torch import nn
from model.radiomics import RadiomicsTeacher


class TokenPool(nn.Module):
    def __init__(self, kind, dropout=.25):
        super().__init__()
        if kind not in ('mean','max','abmil'): raise ValueError(kind)
        self.kind = kind
        if kind == 'abmil':
            self.score = nn.Sequential(nn.Linear(256,128),nn.Tanh(),nn.Dropout(dropout),nn.Linear(128,1))

    def forward(self, x):
        if self.kind == 'mean': return x.mean(dim=1)
        if self.kind == 'max': return x.max(dim=1).values
        return (self.score(x).softmax(dim=1)*x).sum(dim=1)


class FusionPoolingTeacher(RadiomicsTeacher):
    def __init__(self,input_dim,feature_groups,fusion,pool,dropout=.25):
        if fusion not in ('separate','token_concat','residual'): raise ValueError(fusion)
        super().__init__(input_dim,fusion_type='crossattention',dropout=dropout,
                         feature_groups=feature_groups,pa_model='abmil',
                         pa_l2_normalize=False,alignment_topk=None)
        del self.cross_pool, self.ct_risk, self.fusion
        del self.pa_branch.attention, self.pa_branch.post_compression, self.pa_branch.risk_head
        self.strategy = fusion
        # Arm-specific parameters do not shift shared encoder weights or RNG state.
        with torch.random.fork_rng(devices=[]):
            self.pool = TokenPool(pool,dropout)
            if fusion == 'separate':
                self.path_pool = TokenPool(pool,dropout)
            elif fusion == 'token_concat':
                self.token_fusion = nn.Sequential(nn.Linear(512,256),nn.ReLU(),nn.Dropout(dropout))
            else:
                self.norm1, self.norm2 = nn.LayerNorm(256), nn.LayerNorm(256)
                self.residual_dropout = nn.Dropout(dropout)
                self.ffn = nn.Sequential(nn.Linear(256,512),nn.GELU(),nn.Dropout(dropout),
                                         nn.Linear(512,256),nn.Dropout(dropout))
            dims = [512,256,128,1] if fusion == 'separate' else [256,128,1]
            layers = []
            for i,(d_in,d_out) in enumerate(zip(dims,dims[1:])):
                layers.append(nn.Linear(d_in,d_out))
                if i < len(dims)-2:
                    layers.extend([nn.LayerNorm(d_out),nn.ReLU(),nn.Dropout(dropout)])
            self.risk_head = nn.Sequential(*layers)

    def forward(self,ct,pa):
        if pa.ndim != 3 or pa.shape[1:] != (25,1280) or ct.ndim != 2 or len(ct) != len(pa):
            raise ValueError('Require aligned CT matrix and [B,25,1280] pathology')
        queries = self.pa_projection(self.pa_branch.compression(pa))
        tokens = torch.stack([encoder(ct[:,indices]) for encoder,indices in
                              zip(self.ct_encoders,self.feature_groups.values())],dim=1)
        guided,_ = self.coattn(queries,tokens,tokens,need_weights=False)
        if self.strategy == 'separate':
            feature = torch.cat([self.path_pool(queries),self.pool(guided)],dim=1)
        elif self.strategy == 'token_concat':
            feature = self.pool(self.token_fusion(torch.cat([queries,guided],dim=-1)))
        else:
            feature = self.norm1(queries+self.residual_dropout(guided))
            feature = self.pool(self.norm2(feature+self.ffn(feature)))
        risk = self.risk_head(feature).squeeze(-1)
        zero = torch.zeros_like(risk)  # compatibility only; no auxiliary objectives
        return risk,zero,zero
