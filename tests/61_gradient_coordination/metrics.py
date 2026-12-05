"""Patient-level paired metrics; comparable pairs are never treated as iid."""
import numpy as np
from scipy.stats import spearmanr
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc
from sksurv.util import Surv


def comparable(t,e):
    t=np.asarray(t);e=np.asarray(e,bool)
    return np.where(e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:])))


def credit(r,i,j):
    d=r[i]-r[j]
    return np.where(d>1e-8,1.,np.where(d<-1e-8,0.,.5))


def scores(r,ref,fit):
    t=ref.time.to_numpy();e=ref.event.to_numpy();i,j=comparable(t,e);v=credit(r,i,j)
    out=dict(cindex=float(concordance_index_censored(e.astype(bool),t,r)[0]))
    for name,mask in [('EE',e[j]>0),('EC',e[j]==0)]:out[name+'_cindex']=float(v[mask].mean())
    yt=Surv.from_arrays(fit.event.astype(bool),fit.time);yv=Surv.from_arrays(e.astype(bool),t)
    for month in [36,60]:out[f'auc_{month}m']=float(cumulative_dynamic_auc(yt,yv,r,[month])[0][0])
    return out


def change(full,other,ref):
    i,j=comparable(ref.time.to_numpy(),ref.event.to_numpy());a=credit(full,i,j);b=credit(other,i,j)
    return dict(delta_cindex=float((b-a).mean()),spearman=float(spearmanr(full,other).statistic),
        risk_rmse=float(np.sqrt(np.mean((other-full)**2))),
        corrected=int(((a==0)&(b==1)).sum()),destroyed=int(((a==1)&(b==0)).sum()),
        changed_pair_fraction=float((a!=b).mean()),pairs=len(i))
