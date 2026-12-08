"""Parameter-free factorial normalization around an unchanged Test64 teacher."""
import importlib.util
from pathlib import Path
import torch
from torch.nn import functional as F

SOURCE=Path(__file__).resolve().parents[1]/'64_cross_fusion_pooling/models.py'
spec=importlib.util.spec_from_file_location('test64_fusion_models',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
FusionPoolingTeacher=module.FusionPoolingTeacher


class NormalizedTeacher(FusionPoolingTeacher):
    def __init__(self,input_dim,feature_groups,pre_attention=False,pre_concat=False,dropout=.25):
        super().__init__(input_dim,feature_groups,'token_concat','max',dropout)
        self.pre_attention=pre_attention;self.pre_concat=pre_concat
        self.mask=None;self.collect=False;self.diagnostics=[]

    @staticmethod
    def norm(x):return F.layer_norm(x,(256,),eps=1e-5)

    @staticmethod
    def token_norm(x):return x.norm(dim=-1).mean(dim=1)

    def forward(self,ct,pa):
        if ct.ndim!=2 or pa.ndim!=3 or pa.shape[1:]!=(25,1280) or len(ct)!=len(pa):
            raise ValueError('Require aligned CT and [B,25,1280] pathology')
        if self.mask=='ct_input':ct=torch.zeros_like(ct)
        if self.mask=='pa_input':pa=torch.zeros_like(pa)
        q=self.pa_projection(self.pa_branch.compression(pa))
        c=torch.stack([e(ct[:,idx]) for e,idx in zip(self.ct_encoders,self.feature_groups.values())],dim=1)
        qa,ca=(self.norm(q),self.norm(c)) if self.pre_attention else (q,c)
        h,_=self.coattn(qa,ca,ca,need_weights=False)
        qp,hp=(self.norm(q),self.norm(h)) if self.pre_concat else (q,h)
        if self.mask=='direct_pa':qp=torch.zeros_like(qp)
        if self.mask=='guided_ct':hp=torch.zeros_like(hp)
        if self.collect and not self.training:
            # Pre-activation response, split the exact concat layer; exclude shared bias.
            w=self.token_fusion[0].weight
            rp=F.linear(qp,w[:,:256]);rc=F.linear(hp,w[:,256:])
            vals=dict(q_raw=self.token_norm(q),ct_tokens_raw=self.token_norm(c),
                      q_attention=self.token_norm(qa),ct_attention=self.token_norm(ca),
                      h_raw=self.token_norm(h),q_concat=self.token_norm(qp),h_concat=self.token_norm(hp),
                      response_pa=self.token_norm(rp),response_ct=self.token_norm(rc))
            vals['response_pa_to_ct_ratio']=vals['response_pa']/vals['response_ct'].clamp_min(1e-12)
            self.diagnostics.append({k:v.detach().cpu() for k,v in vals.items()})
        feature=self.pool(self.token_fusion(torch.cat([qp,hp],dim=-1)))
        risk=self.risk_head(feature).squeeze(-1);zero=torch.zeros_like(risk)
        return risk,zero,zero


def drain_stats(model):
    if not model.diagnostics:raise RuntimeError('No eval diagnostics collected')
    result={k:float(torch.cat([d[k] for d in model.diagnostics]).mean()) for k in model.diagnostics[0]}
    result['patients']=sum(len(d['q_raw']) for d in model.diagnostics)
    model.diagnostics=[]
    return result
