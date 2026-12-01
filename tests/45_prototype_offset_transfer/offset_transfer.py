"""One outer fold: patient-disjoint base sources, B0-B4 and C increment recovery."""
import argparse,time
import joblib,numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
from sklearn.metrics import r2_score,mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sksurv.util import Surv
from support import *
from crossfit import base_sources,teacher_source
from dataset import load_path_feature,radiomics_feature_groups
from networks import increment_model,offset_risk

def recovery(cohort,x,train,val,sources,teacher,dest,fold):
 dest.mkdir(parents=True,exist_ok=True);ct=sources['ct'];delta=teacher-ct
 np.savez(dest/'risk_targets.npz',ct=ct,teacher=teacher,delta=delta)
 predictions={'C0_crossfit_CT':ct,'teacher_reference':teacher};quality=[]
 for name,target in [('self',ct),('whole',teacher),('delta',delta)]:
  reader,alpha,audit=fit_probe(x.iloc[train].to_numpy(),target[train],'regression',cohort.iloc[train].event)
  r=reader.predict(x.to_numpy());joblib.dump(reader,dest/f'{name}_reader.joblib');dump(dest/f'{name}_selection.json',dict(alpha=alpha,candidates=audit))
  for split,idx in [('train',train),('val',val)]:
   quality.append(dict(target=name,split=split,fold=fold,r2=float(r2_score(target[idx],r[idx])),spearman=float(spearmanr(target[idx],r[idx]).statistic),rmse=float(mean_squared_error(target[idx],r[idx])**.5)))
  if name=='delta':predictions['C4_CT_plus_predicted_delta']=ct+r
  else:
   predictions[f'{name}_recovery']=r
   # Existing recovery ensemble controls use training-only risk calibration.
   def z(v):
    sd=v[train].std()
    if sd<1e-8:raise ValueError('Constant recovered risk')
    return (v-v[train].mean())/sd
   predictions[f'{name}_recovery_plus_CT']=.5*z(r)+.5*z(ct)
 reader,alpha,audit=fit_probe(x.iloc[train].to_numpy(),Surv.from_arrays(cohort.iloc[train].event.to_numpy(bool),cohort.iloc[train].time.to_numpy()),'cox',cohort.iloc[train].event)
 r=reader.predict(x.to_numpy());joblib.dump(reader,dest/'dfs_reader.joblib');dump(dest/'dfs_selection.json',dict(alpha=alpha,candidates=audit))
 predictions['C5_DFS_Ridge_Cox']=r;predictions['C5_DFS_Ridge_Cox_plus_CT']=.5*z(r)+.5*z(ct)
 predictions['oracle_CT_plus_true_delta']=ct+delta
 np.testing.assert_allclose(predictions['oracle_CT_plus_true_delta'],teacher,atol=1e-12,rtol=1e-12)
 for name,r in predictions.items():save_result(dest/name,name,fold,cohort,train,val,r[train],r[val])
 pd.DataFrame(quality).to_csv(dest/'recovery_quality.csv',index=False)
 dump(dest/'complete.json',dict(fold=fold,methods=len(predictions),delta='PAMT teacher calibrated risk minus cross-fitted CT calibrated risk; not pure pathology knowledge',teacher_reference='CT+true delta is an identity check, not a CT-only deployable model'))


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',required=True,type=int,choices=range(5));ap.add_argument('--smoke',action='store_true');args=ap.parse_args();fold=args.fold
 if not torch.cuda.is_available():raise RuntimeError('GPU required')
 torch.set_num_threads(1);device=torch.device('cuda:0');cohort,_,x=inputs();groups=radiomics_feature_groups(list(x.columns),'class')
 train=np.flatnonzero(cohort.split.ne(fold));val=np.flatnonzero(cohort.split.eq(fold))
 dest=HERE/('smoke/BC' if args.smoke else 'private/BC')/f'fold_{fold}'
 if (dest/'complete.json').exists():print('Already completed',dest,flush=True);return
 dest.mkdir(parents=True,exist_ok=True);print('B/C loading fixed EAGLE25, fold',fold,flush=True)
 bags=torch.stack([load_path_feature(p,1280) for p in cohort.pa_path]);assert bags.shape==(721,25,1280)
 # Full source and selection source are different pools: STOP is absent from all FIT base training.
 fitidx,stopidx=train_test_split(train,test_size=.2,random_state=123,stratify=cohort.iloc[train].event)
 fitidx=np.asarray(fitidx);stopidx=np.asarray(stopidx)
 source=base_sources(cohort,x,bags,train,val,dest/'full_sources',device,args.smoke)
 selector=base_sources(cohort,x,bags,fitidx,stopidx,dest/'selector_sources',device,args.smoke)
 base=.5*(source['pa']+source['ct']);inner=.5*(selector['pa']+selector['ct'])
 save_result(dest/'B0','B0',fold,cohort,train,val,base[train],base[val])
 teacher=teacher_source(cohort,fold,train,val,dest)
 if not args.smoke:recovery(cohort,x,train,val,source,teacher,dest/'C',fold)
 for arm in ['B1','B2','B3','B4']:
  selected=None
  for phase,idx,stop,baseline in [('select',fitidx,stopidx,inner),('refit',train,None,base)]:
   scale=StandardScaler().fit(x.iloc[idx]);ct=torch.tensor(scale.transform(x),dtype=torch.float32)
   seed_everything(123);model=increment_model(arm,x.shape[1],groups).to(device)
   fixed=torch.tensor(baseline,dtype=torch.float32,device=device).detach()
   def forward(net,ii,dev):return offset_risk(fixed[ii],net(ct[ii].to(dev),bags[ii].to(dev)))
   model,info=fit(model,forward,cohort,idx,dest/arm/phase,device,epochs=(1 if args.smoke else 30) if phase=='select' else selected,stop=stop)
   if phase=='select':selected=info['selected_epoch'];del model;continue
   rtrain=predict(model,forward,train,device);rval=predict(model,forward,val,device)
   joblib.dump(scale,dest/arm/'scaler.joblib');save_result(dest/arm,arm,fold,cohort,train,val,rtrain,rval,dict(**info,matched_head_width=getattr(model,'matched_head_width',None)))
   with torch.no_grad():
    # Save the learned correction separately; signs alone are not correctness.
    np.savez(dest/arm/'corrections.npz',train=rtrain-base[train],val=rval-base[val])
   del model;torch.cuda.empty_cache()
 dump(dest/'complete.json',dict(fold=fold,offset_arms=5,recovery=not args.smoke,smoke_only=args.smoke,train_indices=train.tolist(),val_indices=val.tolist(),fit_indices=fitidx.tolist(),stop_indices=stopidx.tolist()))
if __name__=='__main__':main()
