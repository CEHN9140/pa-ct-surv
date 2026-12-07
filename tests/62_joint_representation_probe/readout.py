"""Convex, block-penalized Cox with stable analytic Breslow derivatives."""
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler


class Objective:
    def __init__(self,x,time,event,penalties,device):
        order=np.argsort(-np.asarray(time),kind='stable');t=np.asarray(time)[order]
        self.x=torch.tensor(np.asarray(x)[order],dtype=torch.float64,device=device)
        self.e=torch.tensor(np.asarray(event)[order],dtype=torch.float64,device=device)
        self.penalty=torch.tensor(penalties,dtype=torch.float64,device=device)
        ends=np.r_[np.flatnonzero(t[:-1]!=t[1:]),len(t)-1]
        group=np.repeat(np.arange(len(ends)),np.diff(np.r_[-1,ends]))
        self.ends=torch.tensor(ends,device=device);self.group=torch.tensor(group,device=device)
        self.d=torch.zeros(len(ends),dtype=torch.float64,device=device).scatter_add_(0,self.group,self.e)
        self.events=float(self.e.sum());assert self.events>0

    def __call__(self,beta):
        b=torch.tensor(beta,dtype=torch.float64,device=self.x.device);r=self.x@b
        lse=torch.logcumsumexp(r,0)[self.ends]
        logterm=torch.where(self.d>0,self.d.clamp_min(1).log()-lse,torch.full_like(lse,-torch.inf))
        suffix=torch.logcumsumexp(logterm.flip(0),0).flip(0)
        grad_r=(torch.exp(r+suffix[self.group])-self.e)/self.events
        loss=((self.d*lse).sum()-(self.e*r).sum())/self.events+(.5*self.penalty*b.square()).sum()
        grad=self.x.T@grad_r+self.penalty*b
        value=float(loss);g=grad.cpu().numpy()
        if not np.isfinite(value) or not np.isfinite(g).all():raise FloatingPointError('Nonfinite Cox solver')
        return value,g


def fit(xp,xc,time,event,alpha_p,alpha_c,device='cuda',initial=None):
    x=np.concatenate([xp,xc],axis=1).astype(np.float64)
    scaler=StandardScaler().fit(x);z=scaler.transform(x)
    penalty=np.r_[np.full(xp.shape[1],alpha_p),np.full(xc.shape[1],alpha_c)]
    objective=Objective(z,time,event,penalty,device)
    result=minimize(objective,np.zeros(z.shape[1]) if initial is None else initial,method='L-BFGS-B',jac=True,
                    options=dict(maxiter=1000,gtol=1e-7,ftol=1e-12,maxls=40,maxcor=20))
    value,g=objective(result.x);gradient_max=float(np.abs(g).max())
    if not result.success or gradient_max>3e-5:raise RuntimeError(f'Cox failed: {result.message}; gradient={gradient_max}')
    model=dict(coef=result.x,mean=scaler.mean_,scale=scaler.scale_,pa_dim=xp.shape[1],alpha_p=alpha_p,alpha_c=alpha_c)
    return model,dict(iterations=int(result.nit),objective=value,gradient_max=gradient_max,converged=True)


def predict(model,xp,xc):
    x=np.concatenate([xp,xc],axis=1).astype(np.float64)
    return ((x-model['mean'])/model['scale'])@model['coef']
