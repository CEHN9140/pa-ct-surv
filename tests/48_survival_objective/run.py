"""Matched PA/CT bodies; Cox32/Cox128 versus shared/independent PCH scores."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/46_batch_analysis'))
from shared import *
from objective import *
import joblib
from torch import nn
from sksurv.metrics import brier_score,integrated_brier_score,cumulative_dynamic_auc,concordance_index_ipcw
from sksurv.util import Surv
from lifelines import KaplanMeierFitter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE48=Path(__file__).resolve().parent

class SurvivalModel(nn.Module):
 def __init__(self,kind,arm,input_dim,groups,fit_outcomes):
  super().__init__();self.kind=kind;self.arm=arm;self.net=build(kind,input_dim,groups)
  if arm in ['C2','C3']:
   d,k=exposure(torch.tensor(fit_outcomes.time.to_numpy(),dtype=torch.float32));counts=torch.bincount(k[torch.tensor(fit_outcomes.event.to_numpy(bool))],minlength=3)
   if (counts<10).any():raise ValueError(f'Insufficient train-only events per fixed interval: {counts.tolist()}')
   self.alpha=nn.Parameter(torch.log((counts.float()+.5)/(d.sum(0)+1.)))
   if arm=='C3':
    old=self.net.risk_head if kind=='pa' else self.net.risk_head[-1];head=nn.Linear(old.in_features,3)
    with torch.no_grad():head.weight.copy_(old.weight.repeat(3,1));head.bias.copy_(old.bias.repeat(3))
    if kind=='pa':self.net.risk_head=head
    else:self.net.risk_head[-1]=head
 def forward(self,ct,pa):
  z=self.net(pa)[0] if self.kind=='pa' else self.net(ct)
  if self.arm in ['C2','C3']:return self.alpha+z.reshape(len(z),-1).expand(-1,3)
  return z

def probability_metrics(folder,c,tr,va,ztrain,zval,arm):
 folder.mkdir(parents=True,exist_ok=True);is_pch=arm in ['C2','C3'];ttrain=c.iloc[tr].time.to_numpy();etrain=c.iloc[tr].event.to_numpy();grid=np.arange(6.,61.,6.);times=np.r_[grid,24.,36.,60.];times=np.unique(times)
 def hazard(z,t):return pch_cumulative_hazard(z,t) if is_pch else cox_cumulative_hazard(ztrain,ttrain,etrain,z,t)
 def surv(z,t):return pch_survival(z,t) if is_pch else cox_survival(ztrain,ttrain,etrain,z,t)
 def rmst(z):return pch_rmst(z,60.) if is_pch else cox_rmst(ztrain,ttrain,etrain,z,60.)
 yt=Surv.from_arrays(etrain.astype(bool),ttrain);rows=[];preds=[];calibration=[]
 train_risk36=1-surv(ztrain,[36.])[:,0];train_risk60=1-surv(ztrain,[60.])[:,0]
 for split,idx,z in [('train',tr,ztrain),('val',va,zval)]:
  p=c.iloc[idx];score=-rmst(z);s=surv(z,times);assert np.isfinite(s).all() and (s>=0).all() and (s<=1).all() and (np.diff(s,axis=1)<=1e-10).all()
  # Administrative censoring at61 preserves all outcomes needed up to60m,
  # while keeping censoring-weight queries within training support.
  y=Surv.from_arrays((p.event.to_numpy(bool)&(p.time.to_numpy()<=61.)),np.minimum(p.time.to_numpy(),61.))
  out=pair_metrics(score,p.time,p.event)
  out['objective_loss']=float((pch_loss if is_pch else cox_loss)(torch.tensor(z,dtype=torch.float64),torch.tensor(p.time.to_numpy(),dtype=torch.float64),torch.tensor(p.event.to_numpy())))
  out['IBS_6_60']=float(integrated_brier_score(yt,y,s[:,np.searchsorted(times,grid)],grid))
  for m in [24.,36.,60.]:
   sm=surv(z,[m])[:,0];out[f'Uno_{int(m)}m']=float(concordance_index_ipcw(yt,y,hazard(z,[m])[:,0],tau=m)[0])
   if m in [36.,60.]:
    out[f'auc_{int(m)}m']=float(cumulative_dynamic_auc(yt,y,hazard(z,[m])[:,0],[m])[0][0]);out[f'Brier_{int(m)}m']=float(brier_score(yt,y,sm[:,None],[m])[1][0])
  e=p.event.to_numpy(bool);t=p.time.to_numpy();i,j=np.where(e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:])));keep=t[i]<=60;i=i[keep];j=j[keep];et=np.unique(t[i]);h_event=hazard(z,et);column=np.searchsorted(et,t[i]);d=h_event[i,column]-h_event[j,column];out['Antolini_60m']=float(np.mean((d>1e-8)+.5*(abs(d)<=1e-8)));out['Antolini_pairs']=len(i)
  rows.append(dict(split=split,**out));preds.append(pd.DataFrame(dict(patient_id=p.case_id.to_numpy(),split=split,time=t,event=p.event.to_numpy(),risk=score,S36=surv(z,[36.])[:,0],S60=surv(z,[60.])[:,0])))
  if split=='val':
   for m,reference in [(36.,train_risk36),(60.,train_risk60)]:
    predicted=1-surv(z,[m])[:,0];edges=np.unique(np.quantile(reference,[.2,.4,.6,.8]));bins=np.searchsorted(edges,predicted,side='right')
    for b in np.unique(bins):
     member=bins==b;km=KaplanMeierFitter().fit(p.time.to_numpy()[member],p.event.to_numpy()[member]);calibration.append(dict(horizon=m,bin=int(b),n=int(member.sum()),predicted=float(predicted[member].mean()),observed=float(1-km.predict(m)) if (p.time.to_numpy()[member].max()>=m or float(km.survival_function_.iloc[-1,0])==0.) else np.nan,at_risk=int((p.time.to_numpy()[member]>=m).sum())))
 pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False);pd.concat(preds).to_csv(folder/'predictions.csv',index=False);pd.DataFrame(calibration).to_csv(folder/'calibration.csv',index=False)
 np.savez(folder/'survival_predictions.npz',train=ztrain,val=zval,times=times,train_survival=surv(ztrain,times),val_survival=surv(zval,times))
 fig,ax=plt.subplots()
 for m in [36.,60.]:
  q=pd.DataFrame(calibration).query('horizon==@m');ax.plot(q.predicted,q.observed,'o-',label=f'{int(m)}m')
 ax.plot([0,1],[0,1],'k--');ax.set(xlabel='Predicted event probability',ylabel='KM event probability',xlim=(0,1),ylim=(0,1));ax.legend();fig.savefig(folder/'calibration.png',dpi=160);plt.close(fig)
 dump(folder/'complete.json',dict(ranking='negative exact RMST0-60months',objective=arm,probability_evaluation='IPCW from Train only; admin censor evaluation at61m for horizons<=60m'))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,required=True,choices=range(5));ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('GPU required')
 torch.set_num_threads(1);device=torch.device('cuda:0');c,u,x,bags=data();fold=args.fold;tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));order=nested_order(tr,strata(c),123);nfit=round(.8*len(tr));fit=order[:nfit];stop=order[nfit:]
 groups=radiomics_feature_groups(list(x.columns),'class');base=HERE48/('smoke' if args.smoke else 'private')/f'fold_{fold}';base.mkdir(parents=True,exist_ok=True);dump(base/'split.json',dict(train=tr.tolist(),fit=fit.tolist(),stop=stop.tolist(),val=va.tolist()))
 for kind in ['pa','ct']:
  for arm in ['C0','C1','C2','C3']:
   out=base/kind/arm
   if (out/'complete.json').exists():continue
   selected=None
   for phase,idx,held in [('select',fit,stop),('refit',tr,None)]:
    ct,scale=prepared(x,idx);seed_everything(123);model=SurvivalModel(kind,arm,x.shape[1],groups,c.iloc[idx]).to(device);call=lambda net,ii,dev:net(ct[ii].to(dev),bags[ii].to(dev))
    pch=arm in ['C2','C3'];model,info=train(model,call,c,idx,out/phase,device,epochs=(1 if args.smoke else 30) if phase=='select' else selected,stop=held,group_size=128 if arm=='C1' else 32,loss_fn=pch_loss if pch else cox_loss,score_fn=(lambda z:-pch_rmst(z,60.)) if pch else None)
    if phase=='select':selected=info['selected_epoch'];del model;continue
    joblib.dump(scale,out/'scaler.joblib');probability_metrics(out,c,tr,va,raw_predict(model,call,tr,device),raw_predict(model,call,va,device),arm)
    dump(out/'config.json',dict(kind=kind,arm=arm,cuts=[24.,60.],intervals='(0,24],(24,60],(60,infinity)',selection='innerSTOP C-index; -RMST60 for PCH',**info));del model;torch.cuda.empty_cache()
 dump(base/'complete.json',dict(fold=fold,models=2,objectives=4,smoke_only=args.smoke))
if __name__=='__main__':main()
