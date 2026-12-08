"""Keep Test64 token_concat_max exactly; add pre-MHA PAMT as a fourth output."""
import importlib.util
from pathlib import Path
import torch

SOURCE = Path(__file__).resolve().parents[1]/'64_cross_fusion_pooling/models.py'
spec=importlib.util.spec_from_file_location('test64_fusion_models',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
FusionPoolingTeacher=module.FusionPoolingTeacher
from loss.pamt_alignment import pamt_alignment_loss


class TokenConcatMaxPAMT(FusionPoolingTeacher):
    def __init__(self,input_dim,feature_groups,alignment_topk,dropout=.25):
        if alignment_topk not in range(1,len(feature_groups)+1):raise ValueError(alignment_topk)
        super().__init__(input_dim,feature_groups,fusion='token_concat',pool='max',dropout=dropout)
        self.alignment_topk=alignment_topk

    def forward(self,ct,pa):
        if pa.ndim!=3 or pa.shape[1:]!=(25,1280) or ct.ndim!=2 or len(ct)!=len(pa):
            raise ValueError('Require aligned CT and [B,25,1280] pathology')
        queries=self.pa_projection(self.pa_branch.compression(pa))
        tokens=torch.stack([encoder(ct[:,indices]) for encoder,indices in
                            zip(self.ct_encoders,self.feature_groups.values())],dim=1)
        guided,_=self.coattn(queries,tokens,tokens,need_weights=False)
        feature=self.pool(self.token_fusion(torch.cat([queries,guided],dim=-1)))
        risk=self.risk_head(feature).squeeze(-1)
        zero=torch.zeros_like(risk)
        return risk,zero,zero,pamt_alignment_loss(queries,tokens,topk=self.alignment_topk)
