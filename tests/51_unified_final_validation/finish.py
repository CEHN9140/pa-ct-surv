"""Patient-matched checks and seed-level summaries, without pseudoreplication."""
from unified import *

def main():
 c,*_=data();rows=[];index=[]
 for fold in range(5):
  base=HERE51/'private'/f'fold_{fold}';assert (base/'complete.json').exists();tr,va,fit,stop=plan(c,fold)
  for seed in SEEDS:
   assert (base/f'seed_{seed}/complete.json').exists()
   for name in METHODS:
    folder=(base/'deterministic'/name) if name in ['pa_ridge','ct_ridge'] else base/f'seed_{seed}'/name
    assert (folder/'complete.json').exists();pred=pd.read_csv(folder/'predictions.csv',dtype={'patient_id':str});f=pd.read_csv(folder/'metrics.csv')
    for split,idx in [('train',tr),('val',va)]:
     p=pred[pred.split.eq(split)];assert p.patient_id.is_unique and set(p.patient_id)==set(c.iloc[idx].case_id);ref=c.set_index('case_id').loc[p.patient_id];assert np.array_equal(p.event,ref.event) and np.allclose(p.time,ref.time)
     out=metrics(p.risk.to_numpy(),ref,c.iloc[tr]);saved=f[f.split.eq(split)].iloc[0]
     for k,v in out.items():assert abs(saved[k]-v)<1e-6,(seed,name,fold,k)
    rows.extend(f.assign(seed=seed,method=name,deterministic=name in ['pa_ridge','ct_ridge'],alias_of='').to_dict('records'))
    if name=='ct_deepsurv':rows.extend(f.assign(seed=seed,method='student_no_kd',deterministic=False,alias_of='ct_deepsurv').to_dict('records'))
    if name in NEURAL:
     for phase,idx,evaluate in [('select',fit,stop),('refit',tr,va)]:
      values=load_phase(folder/phase,c,idx,evaluate);assert np.isfinite(values[np.r_[idx,evaluate]]).all()
    index.append(dict(method=name,fold=fold,seed=seed,directory=str(folder),deterministic=name in ['pa_ridge','ct_ridge']))
 out=HERE51/'results';out.mkdir(exist_ok=True);f=pd.DataFrame(rows);assert len(f)==330 and not f.duplicated(['method','fold','seed','split']).any();f.to_csv(out/'fold_metrics.csv',index=False)
 keys=['cindex','EE','EC','auc_36m','auc_60m','cox_loss'];seed=f.groupby(['method','seed','split'])[keys].agg(['mean','std']);seed.to_csv(out/'per_seed_summary.csv')
 means=f.groupby(['method','seed','split'])[keys].mean().reset_index();means.to_csv(out/'seed_means.csv',index=False);means.groupby(['method','split'])[keys].agg(['mean','std','min','max']).to_csv(out/'seed_stability.csv')
 comparisons=[('pa_abmil','pa_ridge'),('ct_deepsurv','ct_ridge'),('risk_average','pa_abmil'),('teacher_cross','pa_abmil'),('teacher_cross','risk_average'),('teacher_pamt','teacher_cross'),('teacher_pamt','risk_average'),('student_self_kl','ct_deepsurv'),('student_mse','ct_deepsurv'),('student_kl','ct_deepsurv'),('student_kl','student_self_kl'),('student_kl','student_mse'),('student_kl','ct_ridge')]
 paired=[]
 for method,reference in comparisons:
  for s in SEEDS:
   a=f[f.method.eq(method)&f.seed.eq(s)&f.split.eq('val')].set_index('fold');b=f[f.method.eq(reference)&f.seed.eq(s)&f.split.eq('val')].set_index('fold')
   for fold in range(5):paired.append(dict(method=method,reference=reference,seed=s,fold=fold,**{k:float(a.loc[fold,k]-b.loc[fold,k]) for k in keys}))
 p=pd.DataFrame(paired);p.to_csv(out/'paired_fold_differences.csv',index=False);per=p.groupby(['method','reference','seed'])[keys].mean();per.to_csv(out/'paired_seed_means.csv')
 stability=[]
 for (a,b),g in per.reset_index().groupby(['method','reference']):
  stability.append(dict(method=a,reference=b,delta_mean=float(g.cindex.mean()),seed_delta_sd=float(g.cindex.std(ddof=1)),min_seed_delta=float(g.cindex.min()),max_seed_delta=float(g.cindex.max()),positive_seeds=int(g.cindex.gt(0).sum()),seeds=3))
 pd.DataFrame(stability).to_csv(out/'paired_seed_stability.csv',index=False)
 table=means[means.split.eq('val')].pivot(index='method',columns='seed',values='cindex');table['seed_mean']=table.mean(1);table['seed_SD']=table[SEEDS].std(axis=1,ddof=1)
 report='# Unified final validation\n\nFixed v8 outer folds and fixed internal FIT/STOP across seeds123/456/789; no new method/weight search. Tables compare complete pipelines. Ridge readers are deterministic and shared across seeds; student_no_kd is the identical CT baseline, not an extra trained model. Do not interpret15 seed-fold cells as independent patients.\n\n## Validation C-index: each entry is a five-fold mean\n\n'+table.to_markdown(floatfmt='.4f')+'\n\n## Paired stability: seed-level five-fold mean differences\n\n'+pd.DataFrame(stability).to_markdown(index=False,floatfmt='.4f')+'\n\nNo significance claim follows from3seeds. Teacher/student targets are in-sample; source and student share the innerSTOP pipeline tuning, but Outer Val never selects epochs. This cohort has been repeatedly explored; existing whole-cohort X-only CT filtering remains. No baseline weights initialize teachers or students; CT-self is a prediction-only diagnostic control. Complete stage predictions/checkpoints stay local.\n'
 (out/'report.md').write_text(report);dump(out/'verification.json',dict(complete=True,patients=721,events=251,outer_folds=5,seeds=SEEDS,unique_methods=10,noKD_alias=1,metric_rows=330,deterministic_methods=2,independent_seed_fits_for_ridge=False,paired_comparisons=len(comparisons),source_reuse_seed123='47 PA/CT/PAMT and50 MSE/KL checkpoint replay, no further training'))
if __name__=='__main__':main()
