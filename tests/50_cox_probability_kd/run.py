import argparse,sys,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/49_stratified_cox'))
from common import *
from probability import fit_baseline,log_bins,probability_kl
from targets import teacher_targets
from loss import mse_distill_loss,risk_set_listwise_kd
import joblib
HERE50=Path(__file__).resolve().parent
VARIANTS={'cox_only':('none',0.),'mse10':('mse',10.),'listwise10_T8':('listwise',10.),'probability_kl1':('probability',1.),'probability_kl10':('probability',10.)}

def probability_evaluator():
 spec=importlib.util.spec_from_file_location('probability_eval48',ROOT/'tests/48_survival_objective/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.probability_metrics

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,required=True,choices=range(5));ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('GPU required')
 torch.set_num_threads(1);device=torch.device('cuda:0');c,u,x,bags=data();tr,va,fit,stop=fold_plan(c,a.fold);times=torch.tensor(c.time.to_numpy(),device=device,dtype=torch.float32);events=torch.tensor(c.event.to_numpy(),device=device)
 root=HERE50/('smoke' if a.smoke else 'private')/f'fold_{a.fold}';root.mkdir(parents=True,exist_ok=True);dump(root/'split.json',dict(train=tr.tolist(),val=va.tolist(),fit=fit.tolist(),stop=stop.tolist()));evaluate=probability_evaluator()
 for name,(mode,weight) in VARIANTS.items():
  dest=root/name
  if (dest/'complete.json').exists():continue
  chosen=None
  for phase,idx,held in [('select',fit,stop),('refit',tr,None)]:
   eval_idx=stop if phase=='select' else va;target=teacher_targets(c,x,bags,a.fold,idx,eval_idx,phase,root,device)
   ct,scale=prepared(x,idx);seed_everything(123);model=build('ct',x.shape[1],{}).to(device);call=lambda net,ii,dev:net(ct[ii].to(dev));teacher_risk=torch.tensor(target['risk'],device=device,dtype=torch.float32);teacher_logp=torch.tensor(target['logp'],device=device,dtype=torch.float64);context={}
   def refresh(net):
    r=raw_predict(net,call,idx,device);context['baseline']=fit_baseline(r,c.iloc[idx].time.to_numpy(),c.iloc[idx].event.to_numpy())
   def kd(r,ii,baseline):
    if mode=='mse':return mse_distill_loss(r,teacher_risk[ii])
    if mode=='listwise':return risk_set_listwise_kd(r,teacher_risk[ii],times[ii],events[ii],temperature=8.)
    if mode=='probability':return probability_kl(log_bins(r,baseline),teacher_logp[ii])
    return r.sum()*0.
   def objective(r,ii):
    co=cox_loss(r,times[ii],events[ii]);distill=kd(r,ii,context['baseline']);total=co+weight*distill
    return total,dict(cox_loss=co,kd_loss=distill,total_loss=total)
   model,info=fit_new(model,call,c,idx,dest/phase,device,objective,epochs=(1 if a.smoke else 30) if phase=='select' else chosen,stop=held,group_size=32,refresh=refresh)
   if phase=='select':chosen=info['selected_epoch'];del model;continue
   rt=raw_predict(model,call,tr,device);rv=raw_predict(model,call,va,device);evaluate(dest,c,tr,va,rt,rv,'C0');table=pd.read_csv(dest/'metrics.csv');b=fit_baseline(rt,c.iloc[tr].time.to_numpy(),c.iloc[tr].event.to_numpy())
   for split,ii,r in [('train',tr,rt),('val',va,rv)]:
    rtorch=torch.tensor(r,device=device,dtype=torch.float32);value=float(kd(rtorch,ii,b).detach().cpu());pkl=float(probability_kl(log_bins(rtorch,b),teacher_logp[ii]).detach().cpu());where=table.split.eq(split);table.loc[where,'kd_loss_eval_full']=value;table.loc[where,'probability_KL_to_teacher']=pkl;table.loc[where,'total_loss_eval_full']=table.loc[where,'objective_loss']+weight*value
   table['variant']=name;table['fold']=a.fold;table.to_csv(dest/'metrics.csv',index=False);joblib.dump(scale,dest/'scaler.joblib');dump(dest/'student_baseline.json',dict(origin=b[0],hazard_at_origin=b[1].tolist(),cuts=[24.,60.]));dump(dest/'config.json',dict(variant=name,mode=mode,weight=weight,listwise_T=8. if mode=='listwise' else None,probability_temperature=None,selection='inner STOP global C-index',calibration='own train-only Breslow, refreshed and detached before each epoch and final evaluation',**info));dump(dest/'complete.json',dict(variant=name,fold=a.fold,student='newly initialized CT DeepSurv',teacher='joint PAMT10 test47'))
   del model;torch.cuda.empty_cache()
 full=teacher_targets(c,x,bags,a.fold,tr,va,'refit',root,device);evaluate(root/'teacher_reference',c,tr,va,full['risk'][tr],full['risk'][va],'C0');dump(root/'complete.json',dict(fold=a.fold,students=len(VARIANTS),smoke_only=a.smoke))
if __name__=='__main__':main()
