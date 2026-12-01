"""B/C source predictions: new unimodal models only; never teacher initialization."""
import json,time
import joblib,numpy as np,pandas as pd,torch
from sklearn.preprocessing import StandardScaler
from support import *
from model.abmil_cox import ABMIL
from model.radiomics import DeepSurv

def base_sources(cohort,x,bags,pool,extra,dest,device,smoke=False):
 dest.mkdir(parents=True,exist_ok=True);cache=dest/'crossfit_risks.npz'
 if cache.exists():
  proof=json.loads((dest/'audit.json').read_text());assert proof['pool']==list(map(int,pool)) and proof['extra']==list(map(int,extra)) and proof['smoke_only']==smoke
  assert proof['cohort_sha256']==sha(COHORT) and proof['feature_sha256']==sha(FEATURE)
  return dict(np.load(cache))
 risks={k:np.full(len(cohort),np.nan) for k in ['pa','ct']};all_val={k:[] for k in risks};proof=[]
 for k,comp,held,fitidx,stopidx in crossfit_parts(pool,cohort.event):
  proof.append(dict(inner=k,refit=comp.tolist(),held=held.tolist(),fit=fitidx.tolist(),stop=stopidx.tolist()))
  for kind in ['pa','ct']:
   target=dest/f'inner_{k}'/kind
   states=[]
   for phase,idx,stop,n_epochs in [('select',fitidx,stopidx,1 if smoke else 30),('refit',comp,None,None)]:
    scale=StandardScaler().fit(x.iloc[idx]);ct=torch.tensor(scale.transform(x),dtype=torch.float32)
    seed_everything(123);model=(ABMIL(in_dim=1280,dropout=.25) if kind=='pa' else DeepSurv(x.shape[1],.25)).to(device)
    def forward(net,ii,dev):return net(bags[ii].to(dev))[0] if kind=='pa' else net(ct[ii].to(dev))
    model,info=fit(model,forward,cohort,idx,target/phase,device,epochs=n_epochs or selected,stop=stop)
    if phase=='select':selected=info['selected_epoch'];del model;continue
    rp=predict(model,forward,comp,device);mu=float(rp.mean());sd=float(rp.std())
    if sd<1e-8:raise ValueError('Degenerate calibration')
    risks[kind][held]=(predict(model,forward,held,device)-mu)/sd;all_val[kind].append((predict(model,forward,extra,device)-mu)/sd)
    joblib.dump(scale,target/'scaler.joblib');dump(target/'calibration.json',dict(mean=mu,sd=sd,selected_epoch=selected,normalization_fit='refit-training predictions only'))
    del model;torch.cuda.empty_cache()
 for kind in risks:
  risks[kind][extra]=np.mean(all_val[kind],axis=0);assert np.isfinite(risks[kind][np.r_[pool,extra]]).all()
 np.savez(cache,**risks);dump(dest/'audit.json',dict(pool=list(map(int,pool)),extra=list(map(int,extra)),parts=proof,cohort_sha256=sha(COHORT),feature_sha256=sha(FEATURE),smoke_only=smoke,extra_excluded_from_all_fits=True,calibration='per-inner model refit training mean/population SD; no concatenated target recalibration'))
 return risks

def teacher_source(cohort,fold,train,val,dest):
 source=ROOT/'tests/37_prognostic_signal_audit/results'/f'crossfit_fold_{fold}'
 assert (source/'completed.json').exists()
 cfg=json.loads((source/'run_config.json').read_text());assert cfg['cohort_sha256']==sha(COHORT) and cfg['teacher_alignment_weight']==10 and cfg['teacher']['alignment_topk']==2
 proof=json.loads((source/'patient_splits.json').read_text())
 expected=list(crossfit_parts(train,cohort.event));assert len(proof)==len(expected)==3
 for p,(k,comp,held,fitidx,stopidx) in zip(proof,expected):
  assert p['inner']==k
  for key,idx in [('refit',comp),('held',held),('fit',fitidx),('stop',stopidx)]:assert p[key]==idx.tolist(),key
  assert not (set(val)&(set(p['refit'])|set(p['held'])))
 p=pd.read_csv(source/'teacher_patient_targets.csv',dtype={'case_id':str}).set_index('case_id');v=pd.read_csv(source/'teacher_val_predictions.csv',dtype={'case_id':str}).set_index('case_id')
 assert set(p.index)==set(cohort.iloc[train].case_id) and set(v.index)==set(cohort.iloc[val].case_id)
 p=p.loc[cohort.iloc[train].case_id];v=v.loc[cohort.iloc[val].case_id]
 assert np.array_equal(p.event,cohort.iloc[train].event) and np.allclose(p.time,cohort.iloc[train].time)
 assert np.array_equal(v['dfs.status'],cohort.iloc[val].event) and np.allclose(v['dfs.month'],cohort.iloc[val].time)
 r=np.full(len(cohort),np.nan);r[train]=p.oof;r[val]=v.risk_score;assert np.isfinite(r).all()
 dump(dest/'teacher_reuse_audit.json',dict(source=str(source),config_sha256=sha(source/'run_config.json'),targets_sha256=sha(source/'teacher_patient_targets.csv'),val_sha256=sha(source/'teacher_val_predictions.csv'),verified_inner_held_parts=3,training='strict cross-fitted PAMT10; HELD labels excluded from teacher training/selection',validation='mean of3 calibrated inner-refit teachers',no_weight_loading=True))
 return r
