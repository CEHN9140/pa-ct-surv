"""Radiomics DeepSurv-style MLP; linear log-risk output, no image encoder."""

import torch.nn as nn
import torch
import torch.nn.functional as F

from model.abmil_cox import ABMIL
from model.gabmil_cox import GABMIL
from loss.pamt_alignment import pamt_alignment_loss
from model.fusion import BilinearFusion, ConcatFusion, GatedFusion


class DeepSurv(nn.Module):
    def __init__(self, input_dim, dropout=0.25):
        super().__init__()
        if input_dim < 1 or not 0 <= dropout < 1:
            raise ValueError('Require positive input_dim and 0 <= dropout < 1')
        self.risk_head = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))
        # Official DeepSurv uses GlorotUniform weights and zero dense biases.
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, features):
        return self.risk_head(features).squeeze(-1)


class RadiomicsTeacher(nn.Module):
    """Jointly trained EAGLE ABMIL and direct Radiomics-to-256 fusion teacher."""

    def __init__(self, input_dim, fusion_type='concat', dropout=.25, pa_l2_normalize=False,
                 feature_groups=None, pa_model='abmil', alignment_topk=None):
        super().__init__()
        if fusion_type not in {'concat', 'bilinear', 'gated', 'weighted', 'crossattention'}:
            raise ValueError('Unknown Radiomics teacher fusion')
        self.fusion_type, self.pa_l2_normalize = fusion_type, pa_l2_normalize
        if alignment_topk is not None and (fusion_type != 'crossattention' or not feature_groups
                or not isinstance(alignment_topk, int) or not 1 <= alignment_topk <= len(feature_groups)):
            raise ValueError('Alignment requires crossattention and 1 <= topk <= CT groups')
        self.alignment_topk = alignment_topk
        if pa_model not in {'abmil', 'gabmil'}:
            raise ValueError('Unknown pathology aggregation model')
        self.pa_branch = (GABMIL if pa_model == 'gabmil' else ABMIL)(in_dim=1280, dropout=dropout)
        if fusion_type == 'crossattention':
            indices = [i for group in (feature_groups or {}).values() for i in group]
            if (not feature_groups or any(not group for group in feature_groups.values())
                    or sorted(indices) != list(range(input_dim))):
                raise ValueError('Feature groups must partition all input columns exactly once')
            self.feature_groups = feature_groups
            self.ct_encoders = nn.ModuleList([
                nn.Sequential(nn.Linear(len(group), 256), nn.ReLU(), nn.Dropout(dropout))
                for group in feature_groups.values()])
            for encoder in self.ct_encoders:
                nn.init.xavier_uniform_(encoder[0].weight)
                nn.init.zeros_(encoder[0].bias)
            self.pa_projection = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout))
            self.coattn = nn.MultiheadAttention(256, num_heads=1, dropout=dropout, batch_first=True)
            self.cross_pool = nn.Sequential(nn.Linear(256, 128), nn.Tanh(), nn.Dropout(dropout),
                                            nn.Linear(128, 1))
        else:
            self.ct_encoder = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(dropout))
            nn.init.xavier_uniform_(self.ct_encoder[0].weight)
            nn.init.zeros_(self.ct_encoder[0].bias)
        self.ct_risk = nn.Linear(256, 1)
        if fusion_type in {'concat', 'crossattention'}:
            self.fusion = ConcatFusion(256, 256, 256, dropout, 128)
        elif fusion_type == 'bilinear':
            self.fusion = BilinearFusion(256, 256, 256, dropout)
        elif fusion_type == 'gated':
            self.fusion = GatedFusion(256, 256, 256, dropout, 128)
        else:
            self.risk_weight = nn.Parameter(torch.tensor(0.))

    def forward(self, ct, pa, return_attention=False):
        if ct.ndim != 2 or pa.ndim != 3 or pa.shape[1:] != (25, 1280) or ct.size(0) != pa.size(0):
            raise ValueError('Expected same-patient CT [B,P] and pathology [B,25,1280]')
        if self.pa_l2_normalize:
            pa = F.normalize(pa, p=2, dim=-1, eps=1e-12)
        if self.fusion_type == 'crossattention':
            risk_pa, feature_pa, _, patches = self.pa_branch(pa, return_patch_features=True)
            tokens = torch.stack([encoder(ct[:, indices]) for encoder, indices in
                                  zip(self.ct_encoders, self.feature_groups.values())], dim=1)
            queries = self.pa_projection(patches)
            guided, weights = self.coattn(queries, tokens, tokens, need_weights=return_attention)
            pooled = (guided * self.cross_pool(guided).softmax(dim=1)).sum(dim=1)
            risk = self.fusion(pooled, feature_pa)
            result = (risk, self.ct_risk(tokens.mean(dim=1)).squeeze(-1), risk_pa)
            if self.alignment_topk is not None:
                result = (*result, pamt_alignment_loss(queries, tokens, topk=self.alignment_topk))
            return (*result, weights) if return_attention else result
        risk_pa, feature_pa, _ = self.pa_branch(pa)
        feature_ct = self.ct_encoder(ct)
        risk_ct = self.ct_risk(feature_ct).squeeze(-1)
        if self.fusion_type == 'weighted':
            weight = self.risk_weight.sigmoid()
            risk = weight * risk_ct + (1 - weight) * risk_pa
        else:
            risk = self.fusion(feature_ct, feature_pa)
        return risk, risk_ct, risk_pa
