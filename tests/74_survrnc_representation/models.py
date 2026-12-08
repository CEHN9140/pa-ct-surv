"""Expose existing 256-D pre-risk-head feature without adding model parameters."""
import importlib.util
from pathlib import Path
import torch
SOURCE=Path(__file__).resolve().parents[1]/'65_token_concat_max_pamt/models.py'
spec=importlib.util.spec_from_file_location('pamt65rnc74',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
TokenConcatMaxPAMT=module.TokenConcatMaxPAMT

class RepresentationTeacher(TokenConcatMaxPAMT):
    def forward(self,ct,pa):
        q=self.pa_projection(self.pa_branch.compression(pa))
        c=torch.stack([enc(ct[:,idx]) for enc,idx in zip(self.ct_encoders,self.feature_groups.values())],1)
        h=self.coattn(q,c,c,need_weights=False)[0]
        z=self.pool(self.token_fusion(torch.cat([q,h],dim=-1)))
        risk=self.risk_head(z).squeeze(-1);zero=torch.zeros_like(risk)
        return risk,zero,zero,z,module.pamt_alignment_loss(q,c,topk=self.alignment_topk)
