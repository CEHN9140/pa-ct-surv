from pathlib import Path
import sys,json,hashlib,time,importlib.util,warnings
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc
from sksurv.util import Surv
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from dataset import load_radiomics_cohort,load_radiomics_features,cox_batch_sizes
from loss import cox_loss
from utils import seed_everything
COHORT=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'
UNI=ROOT/'data/pact_v8/trident_uni/all_label_roi64.csv'
FEATURE=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')

def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inputs():
 c=load_radiomics_cohort(COHORT);u=load_radiomics_cohort(UNI).set_index('ct_id').loc[c.ct_id].reset_index();x=load_radiomics_features(FEATURE,c)
 assert len(c)==721 and c.event.sum()==251 and x.shape[1]==413
 for k in ['pa_id','ct_id','event','time','split']:assert np.array_equal(c[k],u[k]),k
 return c,u,x

def crossfit_parts(pool,event):
 pool=np.asarray(pool)
 for k,(tr,he) in enumerate(StratifiedKFold(3,shuffle=True,random_state=123).split(pool,np.asarray(event)[pool])):
  comp=pool[tr];held=pool[he];fit,stop=train_test_split(comp,test_size=.2,random_state=123,stratify=np.asarray(event)[comp])
  yield k,comp,held,np.asarray(fit),np.asarray(stop)

def summarize_bag(x,labels,centers):
 counts=np.bincount(labels,minlength=len(centers));sums=np.zeros(centers.shape,dtype=np.float64);np.add.at(sums,labels,x)
 mask=counts>0;h=np.zeros_like(centers,dtype=np.float32);h[mask]=(sums[mask]/counts[mask,None]-centers[mask]).astype(np.float32)
 return (counts/len(x)).astype(np.float32),h,mask

def pair_metrics(r,t,e):
 r=np.asarray(r);t=np.asarray(t);e=np.asarray(e,dtype=bool)
 i,j=np.where(e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:])))
 d=r[i]-r[j];credit=(d>1e-8).astype(float)+.5*(abs(d)<=1e-8)
 out=dict(cindex=float(concordance_index_censored(e,t,r)[0]))
 for k,m in [('EE',e[j]),('EC',~e[j])]:out[k]=float(credit[m].mean()) if m.any() else None
 return out

def metrics(r,part,training):
 assert np.isfinite(r).all();out=pair_metrics(r,part.time,part.event)
 out['cox_loss']=float(cox_loss(torch.tensor(r,dtype=torch.float64),torch.tensor(part.time.to_numpy()),torch.tensor(part.event.to_numpy())))
 yt=Surv.from_arrays(training.event.to_numpy(bool),training.time.to_numpy());yv=Surv.from_arrays(part.event.to_numpy(bool),part.time.to_numpy())
 for m in [36,60]:out[f'auc_{m}m']=float(cumulative_dynamic_auc(yt,yv,r,[m])[0][0])
 return out

def predict(model,forward,indices,device):
 model.eval()
 with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []),torch.no_grad():
  return np.concatenate([forward(model,np.asarray(indices[i:i+32]),device).detach().cpu().numpy().reshape(-1) for i in range(0,len(indices),32)])

def fit(model,forward,cohort,train,dest,device,epochs=30,stop=None,patience=10):
 """One forward/patient, merged-tail Cox32. A separate epoch RNG fixes patient order."""
 dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4);rows=[];best=-np.inf;best_epoch=0;wait=0;state=None
 sizes=cox_batch_sizes(len(train),32)
 for epoch in range(1,epochs+1):
  model.train();order=np.random.default_rng(123+epoch).permutation(train);pos=0;losses=[]
  for size in sizes:
   group=order[pos:pos+size];pos+=size;optimizer.zero_grad()
   risk=torch.cat([forward(model,np.asarray([i]),device).reshape(-1) for i in group]);part=cohort.iloc[group]
   loss=cox_loss(risk,torch.as_tensor(part.time.to_numpy(),dtype=torch.float32,device=device),torch.as_tensor(part.event.to_numpy(),device=device))
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite Cox loss')
   loss.backward();optimizer.step();losses.append(float(loss.detach().cpu()))
  r=predict(model,forward,train,device);row=dict(epoch=epoch,train_batch_cox=float(np.mean(losses)),train_cindex=pair_metrics(r,cohort.iloc[train].time,cohort.iloc[train].event)['cindex'],risk_sd=float(r.std()))
  if stop is not None:
   r=predict(model,forward,stop,device);row['stop_cindex']=pair_metrics(r,cohort.iloc[stop].time,cohort.iloc[stop].event)['cindex']
   if row['stop_cindex']>best:
    best=row['stop_cindex'];best_epoch=epoch;wait=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
   else:wait+=1
  else:best_epoch=epoch
  rows.append(row);pd.DataFrame(rows).to_csv(dest/'train_log.csv',index=False);print(dest.name,row,flush=True)
  if stop is not None and patience>0 and wait>=patience:break
 if state is not None:model.load_state_dict(state)
 torch.save(model.state_dict(),dest/'model.pt');info=dict(selected_epoch=best_epoch,training_seconds=time.monotonic()-start,parameters=sum(p.numel() for p in model.parameters()),evaluated_epochs=len(rows))
 dump(dest/'training_complete.json',info);return model,info

def save_result(dest,arm,fold,cohort,train,val,rtrain,rval,extra=None):
 dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);rows=[];preds=[]
 for split,idx,r in [('train',train,rtrain),('val',val,rval)]:
  p=cohort.iloc[idx];out=dict(arm=arm,fold=fold,split=split,**metrics(np.asarray(r),p,cohort.iloc[train]));rows.append(out)
  preds.append(pd.DataFrame(dict(patient_id=p.case_id.to_numpy(),fold=fold,split=split,time=p.time.to_numpy(),event=p.event.to_numpy(),risk=r)))
 pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False);pd.concat(preds).to_csv(dest/'predictions.csv',index=False)
 dump(dest/'complete.json',dict(arm=arm,fold=fold,patients=len(cohort),**(extra or {})))

def fit_probe(x,y,task,event,alpha_grid=None):
 # Reuse the validated train-only reader selection from test40, without duplicating it.
 spec=importlib.util.spec_from_file_location('probe40',ROOT/'tests/40_transfer_alignment_stability/analysis.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 if alpha_grid is not None:mod.ALPHAS=alpha_grid
 return mod.fit_probe(np.asarray(x),y,task,np.asarray(event))
