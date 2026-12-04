"""Risk-order and comparable-pair behavior, with explicit Harrell ties."""
import numpy as np
from scipy.stats import rankdata

TOL=1e-8


def spearman_matrix(risks):
    ranks=rankdata(np.asarray(risks),axis=1,method='average')
    if not (np.std(ranks,axis=1)>0).all():raise ValueError('Constant model risk vector')
    return np.corrcoef(ranks)


def comparable(time,event):
    time=np.asarray(time);event=np.asarray(event,dtype=bool)
    return np.where(event[:,None]&((time[:,None]<time[None,:])|
                   ((time[:,None]==time[None,:])&~event[None,:])))


def outcomes(risks,i,j):
    margin=np.asarray(risks)[:,i]-np.asarray(risks)[:,j]
    return np.where(margin>TOL,1,np.where(margin<-TOL,-1,0)).astype(np.int8)


def pair_behavior(code):
    code=np.asarray(code)
    n=code.shape[1]
    if not n:raise ValueError('No comparable pairs')
    wrong=(code==-1).astype(np.float64)
    correct=(code==1).astype(np.float64)
    tied=(code==0).astype(np.float64)
    size=wrong.sum(1)
    intersection=wrong@wrong.T
    union=size[:,None]+size[None,:]-intersection
    jac=np.divide(intersection,union,out=np.ones_like(union),where=union>0)
    conditional=np.divide(intersection,size[:,None],out=np.full_like(union,np.nan),where=size[:,None]>0)
    same=intersection+correct@correct.T+tied@tied.T
    opposite=(wrong@correct.T+correct@wrong.T)/n
    chance_intersection=size[:,None]*size[None,:]/n
    expected_union=size[:,None]+size[None,:]-chance_intersection
    chance_jaccard=np.divide(chance_intersection,expected_union,out=np.ones_like(union),where=expected_union>0)
    return dict(error_jaccard=jac,error_conditional=conditional,opposite_order=opposite,
                outcome_disagreement=1-same/n,chance_error_jaccard=chance_jaccard)


def correction_counts(code,baseline):
    code=np.asarray(code);base=code[baseline]
    corrections=((base==-1)&(code==1)).sum(1)
    destructions=((base==1)&(code==-1)).sum(1)
    tie_gain=((base==-1)&(code==0)).sum(1)+((base==0)&(code==1)).sum(1)
    tie_loss=((base==1)&(code==0)).sum(1)+((base==0)&(code==-1)).sum(1)
    net=corrections-destructions+.5*(tie_gain-tie_loss)
    credit=(code+1)/2.
    np.testing.assert_allclose(net,credit.sum(1)-credit[baseline].sum())
    return dict(corrected=corrections,destroyed=destructions,tie_gain=tie_gain,tie_loss=tie_loss,
                net_credit=net,cindex=credit.mean(1),delta_cindex=net/code.shape[1])


def summarize(values):
    x=np.asarray(values,dtype=float);x=x[np.isfinite(x)]
    if not len(x):return dict(n=0,min=None,q05=None,q25=None,median=None,q75=None,q95=None,max=None,mean=None)
    return dict(n=len(x),min=float(x.min()),q05=float(np.quantile(x,.05)),q25=float(np.quantile(x,.25)),
                median=float(np.median(x)),q75=float(np.quantile(x,.75)),q95=float(np.quantile(x,.95)),
                max=float(x.max()),mean=float(x.mean()))
