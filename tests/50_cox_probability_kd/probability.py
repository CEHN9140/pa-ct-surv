"""Patientwise log time-bin probabilities using a detached train-only Breslow fit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tests/48_survival_objective'))
import numpy as np
import torch
from objective import cox_cumulative_hazard
CUTS=[24.,60.]

def fit_baseline(risk,time,event):
 risk=np.asarray(risk,dtype=float).reshape(-1);origin=float(risk.max());h=cox_cumulative_hazard(risk,time,event,[origin],CUTS)[0]
 if not np.isfinite(h).all() or np.any(h<0) or h[1]<h[0]:raise ValueError('Invalid Breslow baseline')
 return origin,h

def log_bins(risk,baseline):
 origin,h=baseline;z=risk.reshape(-1).double();h=torch.as_tensor(h,dtype=torch.float64,device=z.device).detach();hazard=torch.exp(z-float(origin))[:,None]*h[None,:]
 tiny=torch.finfo(torch.float64).tiny
 def log1minus(x):return (-torch.expm1(-x)).clamp_min(tiny).log()
 p=torch.stack([log1minus(hazard[:,0]),-hazard[:,0]+log1minus((hazard[:,1]-hazard[:,0]).clamp_min(0)),-hazard[:,1]],1)
 return p-torch.logsumexp(p,dim=1,keepdim=True)

def probability_kl(student_logp,teacher_logp):
 teacher=teacher_logp.detach();return (teacher.exp()*(teacher-student_logp)).sum(1).mean()
