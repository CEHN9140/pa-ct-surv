"""Outcome-oriented pair supervision from detached, same-model held-out risks."""
import torch


def pair_targets(time,event,references,parts,arm,margin_cap=1.):
    if arm not in ['B','C','D']:raise ValueError(arm)
    if margin_cap<=0:raise ValueError('Positive margin cap required')
    refs=references.detach();parts=parts.detach()
    if not torch.isfinite(refs).all():raise ValueError('Missing OOF references')
    e=event.bool().view(-1);t=time.view(-1)
    mask=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:]))
    mask&=(parts[:,None]==parts[None,:])&(parts[:,None]>=0)
    if arm=='B':return mask,torch.full_like(t[:,None]-t[None,:],margin_cap)
    delta=refs[:,None,:]-refs[None,:,:]
    margin=delta[:,:,0].clamp_min(0.) if arm=='C' else delta.clamp_min(0.).amax(-1)
    return mask&(margin>1e-8),margin.clamp(max=margin_cap)


def relation_loss(risk,time,event,references,parts,arm,margin_cap=1.):
    mask,margin=pair_targets(time,event,references,parts,arm,margin_cap)
    if not mask.any():return risk.sum()*0.,0
    differences=risk[:,None]-risk[None,:]
    return (margin-differences).clamp_min(0.)[mask].mean(),int(mask.sum())
