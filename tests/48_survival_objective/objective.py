"""Right-closed PCH intervals (0,24], (24,60], (60,infinity); units: months."""
import numpy as np
import torch
CUTS=[24.,60.]
def exposure(time):
 cuts=time.new_tensor(CUTS);lower=time.new_tensor([0.,*CUTS]);upper=time.new_tensor([*CUTS,float('inf')])
 duration=(torch.minimum(time[:,None],upper)-lower).clamp_min(0)
 return duration,torch.bucketize(time.contiguous(),cuts,right=False)
def pch_loss(log_rates,time,event):
 d,k=exposure(time);return (torch.exp(log_rates).mul(d).sum(1)-event*log_rates.gather(1,k[:,None]).squeeze(1)).mean()
def durations(times):
 t=np.asarray(times,dtype=float);return np.maximum(np.minimum(t[:,None],np.array([24.,60.,np.inf]))-np.array([0.,24.,60.]),0)
def pch_cumulative_hazard(log_rates,times):return np.exp(np.asarray(log_rates))@durations(times).T
def pch_survival(log_rates,times):return np.exp(-pch_cumulative_hazard(log_rates,times))
def pch_rmst(log_rates,horizon=60.):
 rates=np.exp(np.asarray(log_rates));width=durations([horizon])[0];out=np.zeros(len(rates));s=np.ones(len(rates))
 for k,d in enumerate(width):
  if d==0:continue
  out+=s*(-np.expm1(-rates[:,k]*d))/rates[:,k];s*=np.exp(-rates[:,k]*d)
 return out
def cox_cumulative_hazard(train_risk,train_time,train_event,risk,times):
 r=np.asarray(train_risk).reshape(-1);t=np.asarray(train_time);e=np.asarray(train_event,dtype=bool);origin=float(r.max());w=np.exp(r-origin);et=np.unique(t[e])
 jumps=np.array([np.sum(e&(t==v))/np.sum(w[t>=v]) for v in et]);H=np.r_[0,np.cumsum(jumps)]
 baseline=H[np.searchsorted(et,times,side='right')];return np.exp(np.asarray(risk).reshape(-1)-origin)[:,None]*baseline[None,:]
def cox_survival(train_risk,train_time,train_event,risk,times):return np.exp(-cox_cumulative_hazard(train_risk,train_time,train_event,risk,times))
def cox_rmst(train_risk,train_time,train_event,risk,horizon=60.):
 events=np.unique(np.asarray(train_time)[np.asarray(train_event,dtype=bool)]);grid=np.r_[0.,events[(events>0)&(events<horizon)],horizon]
 return (cox_survival(train_risk,train_time,train_event,risk,grid[:-1])*np.diff(grid)).sum(1)
