"""Fixed-registry benchmark utilities with explicit stochastic training seeds."""
from pathlib import Path
import sys,time,shutil
ROOT=Path(__file__).resolve().parents[2];HERE51=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests/46_batch_analysis'))
from shared import *
from loss import mse_distill_loss,risk_set_listwise_kd
SEEDS=[123,456,789]
NEURAL=['pa_abmil','ct_deepsurv','teacher_cross','teacher_pamt','student_self_kl','student_mse','student_kl']
METHODS=['pa_ridge','pa_abmil','ct_ridge','ct_deepsurv','risk_average','teacher_cross','teacher_pamt','student_self_kl','student_mse','student_kl']

def plan(c,fold):
 p=ROOT/'tests/47_learning_curve/private'/f'fold_{fold}/n100/selection_split.json';s=json.loads(p.read_text());tr=np.asarray(s['train']);va=np.asarray(s['outer_val']);fit=np.asarray(s['fit']);stop=np.asarray(s['stop'])
 assert set(tr)==set(np.flatnonzero(c.split.ne(fold))) and set(va)==set(np.flatnonzero(c.split.eq(fold)))
 assert set(fit)|set(stop)==set(tr) and not set(fit)&set(stop) and not set(tr)&set(va)
 return tr,va,fit,stop

def kind_of(name):return 'pa' if name=='pa_abmil' else 'teacher' if name.startswith('teacher_') else 'ct'

def risk_average(pa,ct,train):
 a=np.asarray(pa);b=np.asarray(ct);stats={}
 for name,r in [('pa',a),('ct',b)]:
  mean=float(r[train].mean());sd=float(r[train].std())
  if not np.isfinite(sd) or sd<1e-8:raise ValueError('Degenerate risk scale')
  stats[name+'_mean']=mean;stats[name+'_sd']=sd
 return .5*((a-stats['pa_mean'])/(stats['pa_sd']+1e-8)+(b-stats['ct_mean'])/(stats['ct_sd']+1e-8)),stats

def fit_seed(model,call,c,idx,folder,device,objective,seed,epochs=30,stop=None):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);seed_everything(seed);opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4);sizes=cox_batch_sizes(len(idx),32);best=-np.inf;chosen=0;state=None;wait=0;rows=[];steps=0;start=time.monotonic()
 for epoch in range(1,epochs+1):
  model.train();order=np.random.default_rng(seed+epoch).permutation(idx);position=0;parts=[]
  for n in sizes:
   ii=order[position:position+n];position+=n;opt.zero_grad();raw=[call(model,np.asarray([i]),device) for i in ii]
   out=(torch.cat([r[0] for r in raw]),torch.stack([r[-1] for r in raw]).mean()) if isinstance(raw[0],tuple) else torch.cat(raw)
   loss,components=objective(out,ii)
   if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
   loss.backward();opt.step();steps+=1;parts.append({k:float(v.detach().cpu()) for k,v in components.items()})
  r=raw_predict(model,call,idx,device);row=dict(epoch=epoch,optimizer_steps=steps,train_cindex=pair_metrics(r,c.iloc[idx].time,c.iloc[idx].event)['cindex'],**{k:float(np.mean([p[k] for p in parts])) for k in parts[0]})
  if stop is not None:
   r=raw_predict(model,call,stop,device);score=pair_metrics(r,c.iloc[stop].time,c.iloc[stop].event)['cindex'];row['stop_cindex']=score
   if score>best:best=score;chosen=epoch;wait=0;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
   else:wait+=1
  else:chosen=epoch
  rows.append(row);pd.DataFrame(rows).to_csv(folder/'train_log.csv',index=False);print(folder,row,flush=True)
  if stop is not None and wait>=10:break
 if state is not None:model.load_state_dict(state)
 torch.save(model.state_dict(),folder/'model.pt');info=dict(seed=seed,selected_epoch=chosen,optimizer_steps_executed=steps,selected_budget_steps=chosen*len(sizes),training_seconds=time.monotonic()-start,parameters=sum(p.numel() for p in model.parameters()),reused=False)
 dump(folder/'training.json',info);return model,info

def save_phase(folder,c,train,evaluate,risk,phase):
 rows=[]
 for role,idx in [('train',train),('held',evaluate)]:
  p=c.iloc[idx];rows.append(pd.DataFrame(dict(patient_id=p.case_id.to_numpy(),index=idx,role=role,time=p.time.to_numpy(),event=p.event.to_numpy(),risk=risk[idx])))
 pd.concat(rows).to_csv(folder/'risks.csv',index=False)

def load_phase(folder,c,train,evaluate):
 p=pd.read_csv(folder/'risks.csv',dtype={'patient_id':str});r=np.full(len(c),np.nan)
 for role,idx in [('train',train),('held',evaluate)]:
  d=p[p.role.eq(role)];assert d.patient_id.is_unique and set(d.patient_id)==set(c.iloc[idx].case_id)
  ref=c.set_index('case_id').loc[d.patient_id];assert np.array_equal(d.event,ref.event) and np.allclose(d.time,ref.time);r[d['index'].to_numpy(int)]=d.risk
 assert np.isfinite(r[np.r_[train,evaluate]]).all();return r
