"""Fixed-v8 nested training-size curve, with FIT-only scaling and STOP selection."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/46_batch_analysis'))
from shared import *
import joblib
from sksurv.util import Surv
HERE47=Path(__file__).resolve().parent

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,required=True,choices=range(5));ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 if not torch.cuda.is_available():raise RuntimeError('GPU required')
 torch.set_num_threads(1);device=torch.device('cuda:0');c,u,x,bags=data();fold=a.fold;pool=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));order=nested_order(pool,strata(c),123)
 base=HERE47/('smoke' if a.smoke else 'private')/f'fold_{fold}';base.mkdir(parents=True,exist_ok=True)
 groups=radiomics_feature_groups(list(x.columns),'class');mean=bags.mean(1).numpy();membership=[]
 for percent in ([25] if a.smoke else [25,50,75,100]):
  tr=np.sort(order[:round(len(pool)*percent/100)]);folder=base/f'n{percent:03d}';folder.mkdir(exist_ok=True)
  local_order=nested_order(np.sort(tr),strata(c),123);nfit=round(.8*len(tr));fit=local_order[:nfit];stop=local_order[nfit:]
  for i in tr:membership.append(dict(patient_id=c.iloc[i].case_id,percent=percent,fold=fold))
  dump(folder/'selection_split.json',dict(train=tr.tolist(),fit=fit.tolist(),stop=stop.tolist(),outer_val=va.tolist(),events=int(c.iloc[tr].event.sum()),event_time_batch_joint_sampling=True,seed=123))
  for kind in ['pa','ct','teacher']:
   out=folder/kind
   if (out/'complete.json').exists():continue
   selected=None
   for phase,idx,held in [('select',fit,stop),('refit',tr,None)]:
    ct,scale=prepared(x,idx);seed_everything(123);model=build(kind,x.shape[1],groups).to(device)
    call=lambda net,ii,dev:forward(net,kind,ct,bags,ii,dev)
    model,info=train(model,call,c,idx,out/phase,device,epochs=(1 if a.smoke else 30) if phase=='select' else selected,stop=held,alignment=kind=='teacher')
    if phase=='select':selected=info['selected_epoch'];del model;continue
    joblib.dump(scale,out/'scaler.joblib');save_risks(out,kind,fold,c,tr,va,raw_predict(model,call,tr,device),raw_predict(model,call,va,device),dict(percent=percent,train_patients=len(tr),train_events=int(c.iloc[tr].event.sum()),optimizer_steps=info['selected_budget_steps'],selected_epoch=selected))
    del model;torch.cuda.empty_cache()
  if not (folder/'ridge/complete.json').exists():
   reader,alpha,audit=fit_probe(mean[tr],Surv.from_arrays(c.iloc[tr].event.to_numpy(bool),c.iloc[tr].time.to_numpy()),'cox',c.iloc[tr].event,alpha_grid=[10000.] if a.smoke else None)
   (folder/'ridge').mkdir(exist_ok=True);joblib.dump(reader,folder/'ridge/reader.joblib');dump(folder/'ridge/selection.json',dict(alpha=alpha,candidates=audit))
   save_risks(folder/'ridge','ridge',fold,c,tr,va,reader.predict(mean[tr]),reader.predict(mean[va]),dict(percent=percent,train_patients=len(tr),train_events=int(c.iloc[tr].event.sum())))

 pd.DataFrame(membership).to_csv(base/'subset_membership.csv',index=False);dump(base/'complete.json',dict(fold=fold,percentages=[25] if a.smoke else [25,50,75,100],smoke_only=a.smoke))
if __name__=='__main__':main()
