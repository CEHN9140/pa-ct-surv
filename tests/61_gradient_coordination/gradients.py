"""Project only conflicting fused data-gradients, separately per encoder."""
import torch


def dot(a,b):return sum((x*y).sum() for x,y in zip(a,b))

def materialize(grads,params):
    return [torch.zeros_like(p) if g is None else g.detach() for g,p in zip(grads,params)]


def combine(primary,fused,arm,eps=1e-12):
    if arm not in ['A','B','C','D']:raise ValueError(arm)
    dp=dot(primary,primary);df=dot(fused,fused);cross=dot(primary,fused)
    coefficient=cross.clamp(max=0)/(dp+eps) if arm=='D' else cross*0.
    if arm=='C':effective=[g*0. for g in fused]
    else:effective=[g-coefficient*p for p,g in zip(primary,fused)]
    update=effective if arm=='A' else [p+g for p,g in zip(primary,effective)]
    post=dot(primary,effective);normp=dp.sqrt();normf=df.sqrt();normpost=dot(effective,effective).sqrt()
    stats=dict(primary_norm=float(normp),fused_norm=float(normf),raw_dot=float(cross),
        raw_cosine=float(cross/(normp*normf+eps)),post_dot=float(post),
        post_cosine=float(post/(normp*normpost+eps)),removed_norm=float(dot([g-h for g,h in zip(fused,effective)],
                                                                                     [g-h for g,h in zip(fused,effective)]).sqrt()),
        raw_conflict=int(cross<0),post_conflict=int(post< -1e-6*(normp*normpost+eps)))
    return update,stats


def step(model,optimizer,losses,arm):
    lf,lp,lc=losses;groups=model.groups();pa=groups['pa'];ct=groups['ct'];fusion=groups['fusion']
    primary_pa=materialize(torch.autograd.grad(lp,pa+groups['pa_head'],retain_graph=True,allow_unused=True),pa+groups['pa_head'])
    primary_ct=materialize(torch.autograd.grad(lc,ct+groups['ct_head'],retain_graph=True,allow_unused=True),ct+groups['ct_head'])
    fused=materialize(torch.autograd.grad(lf,pa+ct+fusion,retain_graph=arm!='D',allow_unused=True),pa+ct+fusion)
    gf_pa=fused[:len(pa)];gf_ct=fused[len(pa):len(pa)+len(ct)];gf_fusion=fused[len(pa)+len(ct):]
    snapshots={name:[p.detach().clone() for p in groups[name]] for name in ['pa','ct']}
    stats=[]
    for name,primary,gf in [('pa',primary_pa[:len(pa)],gf_pa),('ct',primary_ct[:len(ct)],gf_ct)]:
        update,record=combine(primary,gf,arm)
        if arm=='D':
            for parameter,gradient in zip(groups[name],update):parameter.grad=gradient
        stats.append(dict(branch=name,**record))
    if arm=='D':
        for name,grad in [('pa_head',primary_pa[len(pa):]),('ct_head',primary_ct[len(ct):])]:
            for p,g in zip(groups[name],grad):p.grad=g
        for p,g in zip(fusion,gf_fusion):p.grad=g
    else:
        # Preserve ordinary autograd accumulation in the unprojected controls.
        objective=lf+0.*lp+0.*lc if arm=='A' else lf+lp+lc if arm=='B' else lp+lc
        objective.backward()
        if arm=='C':
            for p,g in zip(fusion,gf_fusion):p.grad=g
    optimizer.step()
    # Actual displacement includes Adam moments and coupled weight decay.
    for record,name,primary in zip(stats,['pa','ct'],[primary_pa[:len(pa)],primary_ct[:len(ct)]]):
        delta=[p.detach()-old for p,old in zip(groups[name],snapshots[name])]
        gd=dot(primary,delta);nd=dot(delta,delta).sqrt();np_=dot(primary,primary).sqrt()
        record.update(actual_primary_dot_displacement=float(gd),
                      actual_descent_cosine=float(-gd/(np_*nd+1e-12)),
                      actual_primary_ascent=int(gd>1e-6*(np_*nd+1e-12)),displacement_norm=float(nd))
    return stats
