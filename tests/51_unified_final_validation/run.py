"""One outer-fold worker; seeds and methods execute sequentially with audited reuse."""
import argparse
import joblib
from sksurv.util import Surv
from unified import *

def deterministic(c,x,bags,tr,va,folder,fold,smoke):
 folder.mkdir(parents=True,exist_ok=True);mean=bags.mean(1).numpy()
 for name,values in [('pa_ridge',mean),('ct_ridge',x.to_numpy())]:
  dest=folder/name
  if (dest/'complete.json').exists():continue
  dest.mkdir(exist_ok=True)
  if name=='pa_ridge':
   source=ROOT/'tests/47_learning_curve/private'/f'fold_{fold}/n100/ridge';model=joblib.load(source/'reader.joblib');expected=pd.read_csv(source/'predictions.csv',dtype={'patient_id':str}).set_index('patient_id').loc[c.case_id]
   np.testing.assert_allclose(model.predict(values),expected.risk,rtol=1e-6,atol=1e-6);shutil.copy2(source/'reader.joblib',dest/'reader.joblib');shutil.copy2(source/'selection.json',dest/'selection.json');dump(dest/'reuse.json',dict(source=str(source),sha256=sha(source/'reader.joblib'),checkpoint_replay=True))
  else:
   model,alpha,audit=fit_probe(values[tr],Surv.from_arrays(c.iloc[tr].event.to_numpy(bool),c.iloc[tr].time.to_numpy()),'cox',c.iloc[tr].event,alpha_grid=[10000.] if smoke else None)
   joblib.dump(model,dest/'reader.joblib');dump(dest/'selection.json',dict(alpha=alpha,candidates=audit))
  risk=model.predict(values);save_risks(dest,name,fold,c,tr,va,risk[tr],risk[va],dict(deterministic=True));np.save(dest/'raw_risk.npy',risk)
 dump(folder/'complete.json',dict(fold=fold,models=2,shared_across_seeds=True))

def source_for(name,fold):
 if name in ['pa_abmil','ct_deepsurv','teacher_pamt']:
  kind={'pa_abmil':'pa','ct_deepsurv':'ct','teacher_pamt':'teacher'}[name];return ROOT/'tests/47_learning_curve/private'/f'fold_{fold}/n100'/kind
 if name in ['student_mse','student_kl']:
  label='mse10' if name=='student_mse' else 'listwise10_T8';return ROOT/'tests/50_cox_probability_kd/private'/f'fold_{fold}'/label
 return None

def reused_model(name,fold,phase,model,c,ct,bags,train,evaluate,folder,device):
 source=source_for(name,fold);ck=source/phase/'model.pt';assert (source/'complete.json').exists();model.load_state_dict(torch.load(ck,map_location=device,weights_only=True))
 call=lambda net,ii,dev:forward(net,kind_of(name),ct,bags,ii,dev)
 risk=np.full(len(c),np.nan);idx=np.r_[train,evaluate];risk[idx]=raw_predict(model,call,idx,device)
 if phase=='refit':
  if name in ['student_mse','student_kl']:
   z=np.load(source/'survival_predictions.npz');expected=np.full(len(c),np.nan);expected[train]=z['train'];expected[evaluate]=z['val']
  else:expected=pd.read_csv(source/'predictions.csv',dtype={'patient_id':str}).set_index('patient_id').loc[c.case_id].risk.to_numpy()
  np.testing.assert_allclose(risk,expected,rtol=1e-4,atol=2e-5)
 folder.mkdir(parents=True,exist_ok=True);shutil.copy2(ck,folder/'model.pt');shutil.copy2(source/phase/'train_log.csv',folder/'source_train_log.csv');info=json.loads((source/phase/'training.json').read_text());info.update(reused=True,seed=123,source=str(ck),checkpoint_sha256=sha(ck))
 dump(folder/'training.json',info);dump(folder/'reuse.json',dict(source=str(source),replayed=True,source_sha256=sha(ck),train_indices=train.tolist(),evaluate_indices=evaluate.tolist()))
 return risk,info

def run_seed(c,x,bags,groups,tr,va,fit,stop,base,fold,seed,device,smoke):
 root=base/f'seed_{seed}';root.mkdir(exist_ok=True);time_tensor=torch.tensor(c.time.to_numpy(),device=device,dtype=torch.float32);event_tensor=torch.tensor(c.event.to_numpy(),device=device)
 for name in NEURAL:
  dest=root/name
  if (dest/'complete.json').exists():continue
  chosen=None
  for phase,idx,held in [('select',fit,stop),('refit',tr,None)]:
   evaluate=stop if phase=='select' else va;ct,scale=prepared(x,idx);seed_everything(seed);kind=kind_of(name);model=build(kind,x.shape[1],groups).to(device);call=lambda net,ii,dev:forward(net,kind,ct,bags,ii,dev)
   if seed==123 and source_for(name,fold) is not None:
    risk,info=reused_model(name,fold,phase,model,c,ct,bags,idx,evaluate,dest/phase,device)
   else:
    target=None
    if name.startswith('student_'):
     source='ct_deepsurv' if name=='student_self_kl' else 'teacher_pamt';target=load_phase(root/source/phase,c,idx,evaluate);target=torch.tensor(target,device=device,dtype=torch.float32).detach()
    def objective(out,ii):
     r,alignment=out if isinstance(out,tuple) else (out,None);co=cox_loss(r,time_tensor[ii],event_tensor[ii]);total=co;components={'cox_loss':co}
     if name=='teacher_pamt':total=total+10*alignment;components['alignment_loss']=alignment
     if target is not None:
      kd=mse_distill_loss(r,target[ii]) if name=='student_mse' else risk_set_listwise_kd(r,target[ii],time_tensor[ii],event_tensor[ii],temperature=8.)
      total=total+10*kd;components['kd_loss']=kd
     components['total_loss']=total;return total,components
    model,info=fit_seed(model,call,c,idx,dest/phase,device,objective,seed,epochs=(1 if smoke else 30) if phase=='select' else chosen,stop=held)
    risk=np.full(len(c),np.nan);allowed=np.r_[idx,evaluate];risk[allowed]=raw_predict(model,call,allowed,device)
   save_phase(dest/phase,c,idx,evaluate,risk,phase)
   if phase=='select':chosen=info['selected_epoch'];del model;continue
   joblib.dump(scale,dest/'scaler.joblib');save_risks(dest,name,fold,c,tr,va,risk[tr],risk[va],dict(seed=seed,selected_epoch=chosen,reused_seed123=bool(info.get('reused',False)),deterministic=False));dump(dest/'config.json',dict(info,method=name,seed=seed,initialization='new; any source checkpoints reused only as completed results, not continued training',teacher='same-seed internally selected PAMT10' if name in ['student_mse','student_kl'] else 'CT-self diagnostic control' if name=='student_self_kl' else None));del model;torch.cuda.empty_cache()
  print('Complete',fold,seed,name,flush=True)
 # Fixed no-fit risk fusion: train-only standardization, no fitted weights.
 for phase,idx,evaluate in [('select',fit,stop),('refit',tr,va)]:
  pa=load_phase(root/'pa_abmil'/phase,c,idx,evaluate);ct=load_phase(root/'ct_deepsurv'/phase,c,idx,evaluate);r,stats=risk_average(pa,ct,idx);dest=root/'risk_average';(dest/phase).mkdir(parents=True,exist_ok=True);dump(dest/phase/'calibration.json',stats);save_phase(dest/phase,c,idx,evaluate,r,phase)
  if phase=='refit':save_risks(dest,'risk_average',fold,c,tr,va,r[tr],r[va],dict(seed=seed,deterministic=False))
 dump(root/'complete.json',dict(seed=seed,methods=8,student_noKD_alias='ct_deepsurv',smoke_only=smoke))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,required=True,choices=range(5));ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('GPU required')
 torch.set_num_threads(1);device=torch.device('cuda:0');c,u,x,bags=data();tr,va,fit,stop=plan(c,a.fold);groups=radiomics_feature_groups(list(x.columns),'class');base=HERE51/('smoke' if a.smoke else 'private')/f'fold_{a.fold}';base.mkdir(parents=True,exist_ok=True)
 dump(base/'split.json',dict(train=tr.tolist(),val=va.tolist(),fit=fit.tolist(),stop=stop.tolist(),same_split_all_seeds=True))
 # Neural jobs start immediately; deterministic readouts run afterwards.
 for seed in ([456] if a.smoke else SEEDS):run_seed(c,x,bags,groups,tr,va,fit,stop,base,a.fold,seed,device,a.smoke)
 deterministic(c,x,bags,tr,va,base/'deterministic',a.fold,a.smoke)
 dump(base/'complete.json',dict(fold=a.fold,seeds=[456] if a.smoke else SEEDS,deterministic_methods=2,smoke_only=a.smoke))
if __name__=='__main__':main()
