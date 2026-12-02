"""Read-only collection-batch and PH diagnostics; no deep-model training."""
import argparse,warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score,f1_score
from lifelines import KaplanMeierFitter,CoxPHFitter,CoxTimeVaryingFitter
from lifelines.statistics import logrank_test,proportional_hazard_test
from scipy.stats import false_discovery_control
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
from shared import *
OUT=HERE/'results';PRIVATE=HERE/'private';PLOTS=HERE/'plots';KNOWN=['第一批','第二批']

def source_risks(c,kind,fold,strict=False):
 if strict:
  root=ROOT/'tests/47_learning_curve/private'/f'fold_{fold}'/'n100'/kind
  p=pd.read_csv(root/'predictions.csv',dtype={'patient_id':str});return p.set_index('patient_id').loc[c.case_id,'risk'].to_numpy()
 names={'pa':'01_单模态病理','ct':'02_单模态CT','teacher':'03_病理CT教师'};root=ROOT/'毕业论文'/names[kind]/'结果'/f'fold_{fold}';allp=[]
 for split in ['train','val']:
  p=pd.read_csv(root/f'{split}_predictions.csv',dtype={'case_id':str})
  if kind=='pa':p.case_id=p.case_id.map(c.set_index('pa_id').ct_id)
  ref=c.set_index('case_id').loc[p.case_id];assert np.array_equal(p['dfs.status'],ref.event) and np.allclose(p['dfs.month'],ref.time)
  allp.append(p.set_index('case_id').risk_score)
 return pd.concat(allp).loc[c.case_id].to_numpy()

def ph_analysis(c,strict=False):
 records=[];effects=[];label='strict47' if strict else 'historical';oof={}
 for kind in ['pa','ct','teacher']:
  frames=[]
  for fold in range(5):
   tr=np.flatnonzero(c.split.ne(fold));va=np.flatnonzero(c.split.eq(fold));r=source_risks(c,kind,fold,strict)
   r=(r-r[tr].mean())/r[tr].std();d=c.iloc[va][['time','event']].copy();d['risk']=r[va];d['fold']=fold;frames.append(d)
   for transform in ['rank','km']:
    fitdata=d.drop(columns='fold');model=CoxPHFitter(penalizer=1e-6).fit(fitdata,'time','event');res=proportional_hazard_test(model,fitdata,time_transform=transform).summary.loc['risk']
    records.append(dict(model=kind,fold=str(fold),source=label,transform=transform,p=float(res.p),statistic=float(res.test_statistic),beta=float(model.params_['risk'])))
   long=[]
   for pid,row in d.iterrows():
    for k,(start,end) in enumerate([(0.,24.),(24.,60.),(60.,np.inf)]):
     if row.time<=start:continue
     long.append(dict(id=int(pid),start=start,stop=min(float(row.time),end),event=int(row.event and row.time<=end),**{f'risk_{j}':float(row.risk) if j==k else 0. for j in range(3)}))
   try:
    model=CoxTimeVaryingFitter(penalizer=.01).fit(pd.DataFrame(long),id_col='id',event_col='event',start_col='start',stop_col='stop')
    for term,row in model.summary.iterrows():effects.append(dict(model=kind,fold=fold,source=label,interval=term,beta=float(row['coef']),HR=float(row['exp(coef)']),p=float(row['p'])))
   except (ValueError,ArithmeticError) as exc:effects.append(dict(model=kind,fold=fold,source=label,error=str(exc)))
  oof[kind]=pd.concat(frames)
  d=oof[kind];model=CoxPHFitter(penalizer=1e-6).fit(d,'time','event',strata=['fold'])
  for transform in ['rank','km']:
   row=proportional_hazard_test(model,d,time_transform=transform).summary.loc['risk'];records.append(dict(model=kind,fold='pooled_fold_stratified',source=label,transform=transform,p=float(row.p),statistic=float(row.test_statistic),beta=float(model.params_['risk'])))
 p=pd.DataFrame(records);p['p_BH']=false_discovery_control(p.p.to_numpy(),method='bh');p.to_csv(OUT/f'ph_tests_{label}.csv',index=False);pd.DataFrame(effects).to_csv(OUT/f'interval_effects_{label}.csv',index=False)


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--strict47',action='store_true');args=ap.parse_args();OUT.mkdir(exist_ok=True);PRIVATE.mkdir(exist_ok=True);PLOTS.mkdir(exist_ok=True)
 c,u,x,bags=data()
 if args.strict47:ph_analysis(c,True);return
 counts=[];fig,ax=plt.subplots()
 for i,(batch,p) in enumerate(c.groupby('source_batch')):
  km=KaplanMeierFitter().fit(p.time,p.event);follow=KaplanMeierFitter().fit(p.time,1-p.event);row=dict(batch=batch,n=len(p),events=int(p.event.sum()),event_fraction=float(p.event.mean()),reverse_KM_followup_median=float(follow.median_survival_time_))
  for t in [12,36,60]:row[f'DFS_{t}m']=float(km.predict(t));row[f'at_risk_{t}m']=int((p.time>=t).sum())
  counts.append(row)
  if batch in KNOWN:km.plot_survival_function(ax=ax,ci_show=True,label=f'Collection {KNOWN.index(batch)+1}')
 ax.set(xlabel='Months',ylabel='DFS probability');fig.savefig(PLOTS/'collection_KM.png',dpi=180);plt.close(fig)
 pd.DataFrame(counts).to_csv(OUT/'batch_outcomes.csv',index=False);a=c[c.source_batch.eq(KNOWN[0])];b=c[c.source_batch.eq(KNOWN[1])];lr=logrank_test(a.time,b.time,a.event,b.event);dump(OUT/'logrank.json',dict(statistic=float(lr.test_statistic),p=float(lr.p_value),groups='two main file-collection batches; singleton supplement separate'))
 means=ROOT/'tests/45_prototype_offset_transfer/private/A/uni_global_mean.npy';manifest=pd.read_csv(means.parent/'cohort_manifest.csv',dtype={'case_id':str});assert np.array_equal(manifest.case_id,c.case_id)
 uni_mean=np.load(means);assert uni_mean.shape==(721,1024);features={'eagle_mean':bags.mean(1).numpy(),'uni_mean':uni_mean,'ct_radiomics':x.to_numpy()};scores=[];batchcox=[]
 trajectories=pd.read_csv(ROOT/'tests/35_pathology_early_steps/results/trajectory.csv');pair_rows=[]
 for fold in range(5):
  train=np.flatnonzero(c.split.ne(fold));val=np.flatnonzero(c.split.eq(fold));known=c.source_batch.isin(KNOWN).to_numpy();tr=train[known[train]];va=val[known[val]];y=c.source_batch.eq(KNOWN[1]).to_numpy(int)
  cache=ROOT/'tests/40_transfer_alignment_stability/private'/f'fold_{fold}'/'temporal.npz';z=np.load(cache);local=dict(features,e5_post=z['e5_post'],e30_post=z['e30_post'])
  for name,v in local.items():
   model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=2000,random_state=123)).fit(v[tr],y[tr]);pred=model.predict(v[va]);scores.append(dict(fold=fold,features=name,n_train=len(tr),n_val=len(va),balanced_accuracy=float(balanced_accuracy_score(y[va],pred)),macro_F1=float(f1_score(y[va],pred,average='macro',labels=[0,1],zero_division=0))))
   joblib=__import__('joblib');joblib.dump(model,PRIVATE/f'{name}_fold_{fold}.joblib')
   scale=StandardScaler().fit(v[tr]);pca=PCA(2,random_state=123).fit(scale.transform(v[tr]));q=pca.transform(scale.transform(v[va]));fig,ax=plt.subplots()
   for group in [0,1]:ax.scatter(*q[y[va]==group].T,s=12,alpha=.7,label=f'Collection{group+1}')
   ax.legend();ax.set(xlabel='Train-fitted PC1',ylabel='Train-fitted PC2');fig.savefig(PLOTS/f'{name}_fold_{fold}_PCA.png',dpi=150);plt.close(fig)
  # Keep all721 in the batch-only DFS control; fixed three-category indicators.
  xx=pd.get_dummies(c.source_batch,dtype=float).reindex(columns=['第一批','第二批','补充'],fill_value=0).to_numpy()[:,1:]
  varying=np.std(xx[train],axis=0)>0
  if varying.any():
   model=CoxPHSurvivalAnalysis(alpha=1.).fit(xx[train][:,varying],Surv.from_arrays(c.iloc[train].event.to_numpy(bool),c.iloc[train].time.to_numpy()));r=model.predict(xx[:,varying])
   batchcox.append(dict(fold=fold,**metrics(r[val],c.iloc[val],c.iloc[train])))
  for epoch in [0,1,3,5,10,20,30]:
   for split,idx in [('train',train),('val',val)]:
    meta=trajectories[(trajectories.fold==fold)&(trajectories.epoch==epoch)&(trajectories.split==split)].iloc[-1];src=ROOT/f'tests/35_pathology_early_steps/results/fold_{fold}/step_{int(meta.step):04d}/{split}_predictions.csv'
    pp=pd.read_csv(src,dtype={'case_id':str}).set_index('case_id').loc[c.iloc[idx].pa_id];p=c.iloc[idx];assert np.allclose(pp['dfs.month'],p.time) and np.array_equal(pp['dfs.status'],p.event)
    r=pp.risk_score.to_numpy();t=p.time.to_numpy();e=p.event.to_numpy(bool);batch=p.source_batch.to_numpy();i,j=np.where(e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:])));d=r[i]-r[j];credit=(d>1e-8).astype(float)+.5*(abs(d)<=1e-8);valid=np.isin(batch[i],KNOWN)&np.isin(batch[j],KNOWN)
    for role,m in [('within',valid&(batch[i]==batch[j])),('cross',valid&(batch[i]!=batch[j])),('supplement',~valid)]:
     for typ,et in [('EE',e[j]),('EC',~e[j])]:
      keep=m&et;pair_rows.append(dict(fold=fold,epoch=epoch,split=split,scope=role,pair_type=typ,pairs=int(keep.sum()),correct_credit=float(credit[keep].sum()),cindex=float(credit[keep].mean()) if keep.any() else np.nan))
 pd.DataFrame(scores).to_csv(OUT/'batch_classification.csv',index=False);pd.DataFrame(batchcox).to_csv(OUT/'batch_only_cox.csv',index=False);pd.DataFrame(pair_rows).to_csv(OUT/'temporal_batch_pairs.csv',index=False)
 ph_analysis(c)
 text='# Collection-batch diagnostics\n\nCollection labels come from the saved source audit, not inferred hospitals or scanners. The one supplement case stays in DFS analyses; main batch classification uses720 patients.\n\n'+pd.DataFrame(counts).to_markdown(index=False,floatfmt='.4f')+'\n\n'+pd.DataFrame(scores).groupby('features')[['balanced_accuracy','macro_F1']].mean().to_markdown(floatfmt='.4f')+'\n\nPH tests on historical validation-selected risk are exploratory; reject/retain PH only cautiously, not from EE weakness alone. Figures and patient-level files remain local.\n'
 (OUT/'report.md').write_text(text);dump(OUT/'complete.json',dict(patients=721,events=251,folds=5,classifier_patients=720,singleton_supplement=1,deep_retraining=False,clinical_batch_validation=False))
if __name__=='__main__':main()
