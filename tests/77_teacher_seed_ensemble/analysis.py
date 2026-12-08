"""Within-fold patient-pair analyses; train-only calibrated risk averaging."""
import numpy as np
from scipy.stats import spearmanr
from sksurv.metrics import concordance_index_censored

def calibrate(train_risks,val_risks):
    train=np.asarray(train_risks,dtype=np.float64);val=np.asarray(val_risks,dtype=np.float64)
    if train.ndim!=2 or val.ndim!=2 or train.shape[0]!=val.shape[0]:raise ValueError('Expected [members,patients] arrays')
    mu=train.mean(1);sd=train.std(1,ddof=0)
    if (sd<=1e-12).any() or not np.isfinite(sd).all():raise ValueError('Degenerate training risk standard deviation')
    return ((train-mu[:,None])/sd[:,None]).mean(0),((val-mu[:,None])/sd[:,None]).mean(0),mu,sd

def pairs(time,event):
    t=np.asarray(time,dtype=np.float32);e=np.asarray(event,bool)
    return np.where(e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:])))

def credit(risk,i,j):
    d=np.asarray(risk)[...,i]-np.asarray(risk)[...,j]
    return np.where(d>1e-8,1.,np.where(d< -1e-8,0.,.5))

def pair_analysis(time,event,member_risks,ensemble_risk,names):
    i,j=pairs(time,event);events=np.asarray(event,bool)
    scores=credit(member_risks,i,j);ens=credit(ensemble_risk,i,j)
    comparisons=[];counts=[];corrections=[];subgroups=[]
    for name,r in list(zip(names,member_risks))+[('ensemble',ensemble_risk)]:
        s=credit(r,i,j)
        for group,use in [('overall',np.ones(len(i),bool)),('EE',events[j]),('EC',~events[j])]:
            subgroups.append(dict(model=name,group=group,pairs=int(use.sum()),cindex=float(s[use].mean())))
    for a in range(len(names)):
        for b in range(a+1,len(names)):
            rho=float(spearmanr(member_risks[a],member_risks[b]).statistic)
            for group,use in [('overall',np.ones(len(i),bool)),('EE',events[j]),('EC',~events[j])]:
                sa,sb=scores[a,use],scores[b,use];wa,wb=sa==0,sb==0;union=wa|wb
                comparisons.append(dict(model_a=names[a],model_b=names[b],group=group,pairs=int(use.sum()),
                    risk_spearman=rho,wrong_jaccard=float((wa&wb).sum()/union.sum()) if union.any() else np.nan,
                    ordering_disagreement_fraction=float((sa!=sb).mean()),
                    a_tied_pairs=int((sa==.5).sum()),b_tied_pairs=int((sb==.5).sum())))
    for group,use in [('overall',np.ones(len(i),bool)),('EE',events[j]),('EC',~events[j])]:
        s=scores[:,use];untied=~(s==.5).any(0);correct=(s==1).sum(0)
        counts.append(dict(group=group,category='any_risk_tie',count=int((~untied).sum()),denominator=int(use.sum()),fraction=float((~untied).mean())))
        for k in range(4):
            n=int(((correct==k)&untied).sum());den=int(untied.sum())
            counts.append(dict(group=group,category=f'{k}_correct',count=n,denominator=den,fraction=n/den if den else np.nan))
        for m,name in enumerate(names):
            a=scores[m,use];b=ens[use]
            corrections.append(dict(member=name,group=group,pairs=int(use.sum()),
                wrong_to_correct=int(((a==0)&(b==1)).sum()),correct_to_wrong=int(((a==1)&(b==0)).sum()),
                credit_gain_pairs=int((b>a).sum()),credit_loss_pairs=int((b<a).sum()),
                net_credit=float((b-a).sum()),delta_cindex=float((b-a).mean())))
        # Descriptive majority votes can be cyclic; never used as patient risk scores.
        counts.append(dict(group=group,category='pair_majority_correct_descriptive',count=int(((correct>=2)&untied).sum()),
            denominator=int(untied.sum()),fraction=float((correct[untied]>=2).mean()) if untied.any() else np.nan))
    return comparisons,counts,corrections,subgroups
