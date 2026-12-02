"""Shared new-study trainer; previous main/tests are imported read-only."""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/46_batch_analysis'))
from shared import *
HERE49=Path(__file__).resolve().parent

def fold_plan(c,fold):
 p=ROOT/'tests/47_learning_curve/private'/f'fold_{fold}/n100/selection_split.json';s=json.loads(p.read_text());tr=np.asarray(s['train']);va=np.asarray(s['outer_val']);fit=np.asarray(s['fit']);stop=np.asarray(s['stop'])
 assert set(tr)==set(np.flatnonzero(c.split.ne(fold))) and set(va)==set(np.flatnonzero(c.split.eq(fold)))
 assert set(fit)|set(stop)==set(tr) and not set(fit)&set(stop) and not set(tr)&set(va)
 return tr,va,fit,stop

def conditional_pairs(r,part):
 r=np.asarray(r);t=part.time.to_numpy();e=part.event.to_numpy(bool);b=part.source_batch.to_numpy();known=np.isin(b,['第一批','第二批'])
 i,j=np.where(e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:])));d=r[i]-r[j];credit=(d>1e-8).astype(float)+.5*(abs(d)<=1e-8);valid=known[i]&known[j];masks={'within':valid&(b[i]==b[j]),'cross':valid&(b[i]!=b[j]),'supplement':~valid};out={}
 for name,m in masks.items():
  out[name+'_pairs']=int(m.sum());out[name+'_credit']=float(credit[m].sum());out[name+'_cindex']=float(credit[m].mean()) if m.any() else None
  for typ,ee in [('EE',e[j]),('EC',~e[j])]:
   use=m&ee;out[f'{name}_{typ}_pairs']=int(use.sum());out[f'{name}_{typ}']=float(credit[use].mean()) if use.any() else None
 return out

def fit_new(model,call,c,idx,folder,device,objective,epochs=30,stop=None,group_size=32,selector=None,refresh=None):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);seed_everything(123);opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4);sizes=cox_batch_sizes(len(idx),group_size);best=-np.inf;chosen=0;state=None;wait=0;rows=[];steps=0;start=time.monotonic()
 for epoch in range(1,epochs+1):
  if refresh is not None:refresh(model)
  model.train();order=np.random.default_rng(123+epoch).permutation(idx);position=0;components=[]
  for n in sizes:
   ii=order[position:position+n];position+=n;opt.zero_grad();raw=[call(model,np.asarray([i]),device) for i in ii]
   if isinstance(raw[0],tuple):out=(torch.cat([r[0] for r in raw]),torch.stack([r[-1] for r in raw]).mean())
   else:out=torch.cat(raw)
   loss,parts=objective(out,ii)
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
   loss.backward();opt.step();steps+=1;components.append({k:float(v.detach().cpu()) for k,v in parts.items()})
  rp=raw_predict(model,call,idx,device);row=dict(epoch=epoch,optimizer_steps=steps,train_cindex=pair_metrics(rp,c.iloc[idx].time,c.iloc[idx].event)['cindex'],**{k:float(np.mean([p[k] for p in components])) for k in components[0]})
  if stop is not None:
   r=raw_predict(model,call,stop,device);row['stop_global_cindex']=pair_metrics(r,c.iloc[stop].time,c.iloc[stop].event)['cindex'];score=selector(r,stop) if selector else row['stop_global_cindex'];row['stop_selection_score']=score
   if score>best:best=score;chosen=epoch;wait=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
   else:wait+=1
  else:chosen=epoch
  rows.append(row);pd.DataFrame(rows).to_csv(folder/'train_log.csv',index=False);print(folder,row,flush=True)
  if stop is not None and wait>=10:break
 if state is not None:model.load_state_dict(state)
 if refresh is not None:refresh(model)
 torch.save(model.state_dict(),folder/'model.pt');info=dict(selected_epoch=chosen,optimizer_steps=steps,selected_budget_steps=chosen*len(sizes),group_sizes=sizes,training_seconds=time.monotonic()-start,parameters=sum(p.numel() for p in model.parameters()))
 dump(folder/'training.json',info);return model,info
