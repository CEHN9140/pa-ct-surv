"""Existing Test65 teacher with only its fixed token-count assertion generalized."""
import importlib.util
from pathlib import Path
import torch
SOURCE=Path(__file__).resolve().parents[1]/'65_token_concat_max_pamt/models.py'
spec=importlib.util.spec_from_file_location('pamt65views76',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
TokenConcatMaxPAMT=module.TokenConcatMaxPAMT

class MultiViewTeacher(TokenConcatMaxPAMT):
    def forward(self,ct,pa):
        if pa.ndim!=3 or pa.size(1) not in (20,25) or pa.size(2)!=1280 or ct.ndim!=2 or len(ct)!=len(pa):
            raise ValueError('Require aligned CT and [B,20 or25,1280] pathology')
        q=self.pa_projection(self.pa_branch.compression(pa))
        c=torch.stack([enc(ct[:,idx]) for enc,idx in zip(self.ct_encoders,self.feature_groups.values())],dim=1)
        h=self.coattn(q,c,c,need_weights=False)[0]
        z=self.pool(self.token_fusion(torch.cat([q,h],dim=-1)))
        r=self.risk_head(z).squeeze(-1);zero=torch.zeros_like(r)
        return r,zero,zero,module.pamt_alignment_loss(q,c,topk=self.alignment_topk)


def sample_subbag(pa,generator,keep=20):
    """Uniform sampling without replacement; keep original order and real rows."""
    if not 1<=keep<=pa.size(1):raise ValueError('Invalid retained count')
    indices=torch.stack([torch.randperm(pa.size(1),generator=generator)[:keep].sort().values for _ in range(len(pa))]).to(pa.device)
    return pa.gather(1,indices[:,:,None].expand(-1,-1,pa.size(2))),indices
