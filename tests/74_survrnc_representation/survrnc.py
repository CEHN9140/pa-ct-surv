"""Paper-denominator single-view SurvRNC, based on official censor case table.

MIT Copyright(c)2024 Numan Saeed; see vendor/LICENSE.
Intentional differences versus official ProgRnCLoss are documented in SOURCE_REVIEW.md.
"""
import torch
from torch import nn

# Official _func mapping: 1=negative, 2=uncertain, 0=ignore.
CASE_TABLE={
 -11:{11:1,12:0,13:1,1:2,2:2,3:1},
  11:{11:1,12:0,13:1,1:2,2:2,3:1},
  10:{11:2,12:0,13:2,1:2,2:2,3:2},
 -10:{11:2,12:2,13:2,1:2,2:2,3:2},
   1:{11:1,12:2,13:2,1:2,2:2,3:2},
  -1:{11:1,12:0,13:2,1:2,2:2,3:2},
   0:{11:2,12:2,13:2,1:2,2:2,3:2}}

def official_relation_codes(times,events):
    """Exact official pre-positive-inclusion case classification [anchor,pos,neg]."""
    times=times.flatten();events=events.flatten().long();n=len(times)
    delta=times[None,:]-times[:,None]
    radius=delta.abs()[:,:,None];candidate=delta[:,None,:]
    category=torch.where(candidate>radius,3,torch.where(-candidate>radius,1,
        torch.where((candidate.abs()<=radius)&(candidate.abs()>0),2,0)))
    raw=torch.where(category!=0,events[None,None,:]*10+category,0)
    cases=(10*events[:,None]+events[None,:])*delta.sign().long()
    lookup=torch.arange(14,device=times.device).expand(23,14).clone()
    for case,mapping in CASE_TABLE.items():
        for old,new in mapping.items():lookup[case+11,old]=new
    codes=lookup[(cases+11)[:,:,None],raw]
    eye=torch.eye(n,dtype=torch.bool,device=times.device)
    return codes.masked_fill(eye[:,:,None]|eye[:,None,:]|eye[None,:,:],0)


def relation_weights(times,events,uncertain_weight=.5):
    """Official censor cases; observed-pair distance ties use paper's >= rule."""
    events=events.flatten().bool();times=times.flatten();n=len(times)
    codes=official_relation_codes(times,events)
    weights=(codes==1).to(times.dtype)+(codes==2).to(times.dtype)*uncertain_weight
    delta=times[None,:]-times[:,None];radius=delta.abs()[:,:,None]
    # Exact anchor-positive event times: all observed candidate distance comparisons
    # are known, including ties. Censored candidates to the right beyond the radius
    # are guaranteed farther; otherwise they retain uncertainty weight.
    known_pair=events[:,None]&events[None,:]
    known_candidate=(delta.abs()[:,None,:]>=radius).to(times.dtype)
    censored_candidate=torch.where(delta[:,None,:]>=radius,torch.ones_like(weights),
                                    torch.full_like(weights,uncertain_weight))
    observed_pair_weights=torch.where(events[None,None,:],known_candidate,censored_candidate)
    weights=torch.where(known_pair[:,:,None],observed_pair_weights,weights)
    eye=torch.eye(n,dtype=torch.bool,device=times.device)
    return weights.masked_fill(eye[:,:,None]|eye[:,None,:]|eye[None,:,:],0)


class SurvRNCLoss(nn.Module):
    def __init__(self,temperature=2.,uncertain_weight=.5,min_events=3):
        super().__init__()
        if temperature<=0 or not 0<=uncertain_weight<=1:raise ValueError('Invalid loss parameters')
        self.temperature=temperature;self.uncertain_weight=uncertain_weight;self.min_events=min_events
        self.last_counts={}
    def forward(self,features,times,events):
        n=len(features);times=times.flatten().to(features);events=events.flatten().to(features.device)
        if features.ndim!=2 or len(times)!=n or len(events)!=n:raise ValueError('Patient alignment/shape mismatch')
        self.last_counts=dict(patients=n,events=int(events.sum()),valid_anchors=0,valid_positive_pairs=0)
        if n<3 or int(events.sum())<self.min_events:return features.sum()*0
        weights=relation_weights(times,events,self.uncertain_weight)
        eye=torch.eye(n,dtype=torch.bool,device=features.device)
        valid=~eye
        self.last_counts.update(valid_anchors=n,valid_positive_pairs=int(valid.sum()),
            pairs_with_comparators=int((weights.sum(-1)>0).sum()))
        # Positive-only denominators give zero terms, retained in paper Eq3 average.
        weights=weights+eye[None,:,:]*valid[:,:,None].to(features.dtype)
        logits=-torch.linalg.vector_norm(features[:,None,:]-features[None,:,:],dim=-1)/self.temperature
        logweights=weights.clamp_min(torch.finfo(features.dtype).tiny).log().masked_fill(weights==0,-torch.inf)
        den=torch.logsumexp((logits[:,None,:]+logweights)[valid],dim=-1)
        return (den-logits[valid]).mean()
