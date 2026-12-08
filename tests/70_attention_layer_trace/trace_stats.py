"""Patient-local token geometry and softmax-relevant score variation."""
import math
import torch
from torch.nn import functional as F


def token_stats(x):
    x=x.double();n=x.size(1)
    norms=x.norm(dim=-1);valid=norms>1e-12
    unit=F.normalize(x,dim=-1,eps=1e-12);cos=unit@unit.transpose(-2,-1)
    mask=valid[:,:,None]&valid[:,None,:]&~torch.eye(n,dtype=torch.bool,device=x.device)[None]
    count=mask.sum((1,2));mean=(cos*mask).sum((1,2))/count.clamp_min(1)
    mean=torch.where(count>0,mean,torch.full_like(mean,float('nan')))
    spread=x-x.mean(1,keepdim=True)
    return dict(token_l2_mean=norms.mean(1),token_l2_cv=norms.std(1,unbiased=False)/norms.mean(1).clamp_min(1e-12),
        feature_rms=x.square().mean((1,2)).sqrt(),token_spread_rms=spread.square().mean((1,2)).sqrt(),
        centered_energy_ratio=spread.square().sum((1,2))/x.square().sum((1,2)).clamp_min(1e-24),
        cosine_mean=mean,zero_token_fraction=(~valid).double().mean(1))


def score_stats(s):
    s=s.double();centered=s-s.mean(-1,keepdim=True)
    specific=centered-centered.mean(1,keepdim=True)
    # This removes both softmax-invisible row shifts and a preference shared by all Queries.
    result=dict(logit_min=s.amin((1,2)),logit_max=s.amax((1,2)),
        row_range_mean=(s.amax(-1)-s.amin(-1)).mean(1),row_std_mean=s.std(-1,unbiased=False).mean(1),
        row_offset_std=s.mean(-1).std(1,unbiased=False),
        row_centered_rms=centered.square().mean((1,2)).sqrt(),
        query_specific_relative_rms=specific.square().mean((1,2)).sqrt(),
        query_specific_energy_ratio=specific.square().sum((1,2))/centered.square().sum((1,2)).clamp_min(1e-24))
    result['row_centered_query_cosine']=token_stats(centered)['cosine_mean']
    return result


def attention_stats(a):
    a=a.double();log=a.clamp_min(1e-30).log();ent=-(a*log).sum(-1)
    result=token_stats(a)
    result.update(entropy_mean=ent.mean(1),normalized_entropy_mean=ent.mean(1)/math.log(a.size(-1)),
        kl_to_uniform=(math.log(a.size(-1))-ent).mean(1),top1_probability_mean=a.amax(-1).mean(1),
        max_query_range=(a.amax(1)-a.amin(1)).amax(-1),
        query_weight_spread_rms=(a-a.mean(1,keepdim=True)).square().mean((1,2)).sqrt())
    return result
