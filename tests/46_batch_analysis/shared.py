"""Common fixed-cohort utilities for tests46-48; imports existing validated helpers."""
from pathlib import Path
import sys,json,time
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests/45_prototype_offset_transfer'));sys.path.insert(0,str(ROOT))
from support import inputs,sha,dump,metrics,pair_metrics,fit_probe
from dataset import load_path_feature,radiomics_feature_groups,cox_batch_sizes
from model.abmil_cox import ABMIL
from model.radiomics import DeepSurv,RadiomicsTeacher
from loss import cox_loss
from utils import seed_everything

def nested_order(pool,strata,seed=123):
 pool=np.asarray(pool);strata=np.asarray(strata);rng=np.random.default_rng(seed);labels=np.unique(strata[pool])
 queues=[rng.permutation(pool[strata[pool]==k]) for k in labels];sizes=np.array(list(map(len,queues)));used=np.zeros(len(queues),int);out=[];tie=rng.uniform(0,1e-8,len(queues))
 for n in range(1,len(pool)+1):
  deficit=n*sizes/len(pool)-used+tie;deficit[used==sizes]=-np.inf;k=int(deficit.argmax());out.append(queues[k][used[k]]);used[k]+=1
 return np.asarray(out)

def strata(c):return (c.event.astype(str)+'_'+np.digitize(c.time,[12,36,60],right=True).astype(str)+'_'+c.source_batch).to_numpy()

@lru_cache(None)
def data():
 c,u,x=inputs();audit=pd.read_csv(ROOT/'data/pact_v8/eagle_top25/split_audit.csv',dtype={'ct_id':str,'pa_id':str}).set_index('ct_id').loc[c.ct_id]
 assert np.array_equal(audit.pa_id,c.pa_id) and np.array_equal(audit['split'],c['split'])
 c=c.copy();c['source_batch']=audit.source_batch.to_numpy();assert c.source_batch.notna().all()
 bags=torch.stack([load_path_feature(p,1280) for p in c.pa_path]);assert bags.shape==(721,25,1280)
 return c,u,x,bags

def build(kind,input_dim,groups):
 if kind=='pa':return ABMIL(in_dim=1280,dropout=.25)
 if kind=='ct':return DeepSurv(input_dim,.25)
 if kind=='teacher':return RadiomicsTeacher(input_dim,'crossattention',dropout=.25,feature_groups=groups,alignment_topk=2)
 raise ValueError(kind)

def prepared(x,fit):
 scale=StandardScaler().fit(x.iloc[fit]);return torch.tensor(scale.transform(x),dtype=torch.float32),scale

def forward(model,kind,ct,bags,idx,device):
 if kind=='pa':return model(bags[idx].to(device))[0]
 if kind=='ct':return model(ct[idx].to(device))
 return model(ct[idx].to(device),bags[idx].to(device))

def raw_predict(model,call,idx,device):
 model.eval();out=[]
 with torch.random.fork_rng(devices=[0] if device.type=='cuda' else []),torch.no_grad():
  for j in range(0,len(idx),32):
   z=call(model,np.asarray(idx[j:j+32]),device);z=z[0] if isinstance(z,tuple) else z;out.append(z.detach().cpu().numpy())
 return np.concatenate(out)

def train(model,call,c,fit,folder,device,epochs=30,stop=None,group_size=32,loss_fn=None,score_fn=None,alignment=False):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);seed_everything(123)
 optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4);sizes=cox_batch_sizes(len(fit),group_size)
 best=-np.inf;chosen=0;state=None;wait=0;steps=0;rows=[];start=time.monotonic();loss_fn=loss_fn or cox_loss;score_fn=score_fn or (lambda r:np.asarray(r).reshape(-1))
 for epoch in range(1,epochs+1):
  model.train();order=np.random.default_rng(123+epoch).permutation(fit);position=0;losses=[]
  for size in sizes:
   idx=order[position:position+size];position+=size;optimizer.zero_grad();values=[];align=[]
   for i in idx:
    z=call(model,np.array([i]),device)
    if isinstance(z,tuple):values.append(z[0]);align.append(z[-1])
    else:values.append(z)
   z=torch.cat(values);p=c.iloc[idx];loss=loss_fn(z,torch.tensor(p.time.to_numpy(),device=device,dtype=torch.float32),torch.tensor(p.event.to_numpy(),device=device))
   if alignment:loss=loss+10*torch.stack(align).mean()
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training objective')
   loss.backward();optimizer.step();steps+=1;losses.append(float(loss.detach().cpu()))
  rp=raw_predict(model,call,fit,device);row=dict(epoch=epoch,optimizer_steps=steps,patient_exposures=epoch*len(fit),train_objective=float(np.mean(losses)),train_cindex=pair_metrics(score_fn(rp),c.iloc[fit].time,c.iloc[fit].event)['cindex'])
  if stop is not None:
   r=raw_predict(model,call,stop,device);row['stop_cindex']=pair_metrics(score_fn(r),c.iloc[stop].time,c.iloc[stop].event)['cindex']
   if row['stop_cindex']>best:best=row['stop_cindex'];chosen=epoch;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};wait=0
   else:wait+=1
  else:chosen=epoch
  rows.append(row);pd.DataFrame(rows).to_csv(folder/'train_log.csv',index=False);print(folder, row,flush=True)
  if stop is not None and wait>=10:break
 if state is not None:model.load_state_dict(state)
 torch.save(model.state_dict(),folder/'model.pt');info=dict(selected_epoch=chosen,training_seconds=time.monotonic()-start,optimizer_steps_executed=steps,selected_budget_steps=chosen*len(sizes),patient_count=len(fit),group_sizes=sizes,parameters=sum(p.numel() for p in model.parameters()))
 dump(folder/'training.json',info);return model,info

def save_risks(folder,kind,fold,c,tr,va,rtr,rva,extra=None):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);rows=[];preds=[]
 for split,idx,r in [('train',tr,rtr),('val',va,rva)]:
  p=c.iloc[idx];rows.append(dict(model=kind,fold=fold,split=split,**metrics(r,p,c.iloc[tr]),**(extra or {})))
  preds.append(pd.DataFrame(dict(patient_id=p.case_id.to_numpy(),fold=fold,split=split,time=p.time.to_numpy(),event=p.event.to_numpy(),risk=r)))
 pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False);pd.concat(preds).to_csv(folder/'predictions.csv',index=False)
 dump(folder/'complete.json',dict(model=kind,fold=fold))
