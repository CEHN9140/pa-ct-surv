"""Two missing ensemble controls, using exactly the test40 linear reader."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score,mean_squared_error
from sksurv.util import Surv
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tests/40_transfer_alignment_stability'))
from analysis import (COHORT,FEATURE,ALPHAS,fit_probe,risk_source,zscore,metrics,pairs,
                      load_radiomics_cohort,load_radiomics_features,cv_splits)


def paired_interval(cohort,risks_a,risks_b,repeats=1000):
    """Resample patients within each saved validation fold; pairs are dependent."""
    rng=np.random.default_rng(123);draws=np.zeros(repeats);observed=[]
    for fold,(_,val) in enumerate(cv_splits(cohort)):
        part=cohort.iloc[val];a=pairs(risks_a[fold][val],part.time,part.event);b=pairs(risks_b[fold][val],part.time,part.event)
        np.testing.assert_array_equal(a[['i','j']],b[['i','j']])
        delta=a.credit.to_numpy()-b.credit.to_numpy();observed.append(delta.mean())
        counts=rng.multinomial(len(val),np.full(len(val),1/len(val)),size=repeats)
        w=counts[:,a.i.to_numpy()]*counts[:,a.j.to_numpy()]
        # Very small synthetic/bootstrap samples may contain no comparable pair.
        # Redraw those replicates rather than inventing a C-index or propagating NaN.
        if len(delta)==0:raise ValueError('Validation fold has no comparable pairs')
        for _ in range(100):
            bad=w.sum(1)==0
            if not bad.any():break
            replacement=rng.multinomial(len(val),np.full(len(val),1/len(val)),size=int(bad.sum()))
            w[bad]=replacement[:,a.i.to_numpy()]*replacement[:,a.j.to_numpy()]
        if (w.sum(1)==0).any():raise RuntimeError('Cannot draw comparable bootstrap sample')
        draws+=(w@delta)/w.sum(1)/5
    return dict(delta=float(np.mean(observed)),lower=float(np.quantile(draws,.025)),upper=float(np.quantile(draws,.975)),positive_folds=int(np.sum(np.asarray(observed)>0)))


def main():
    out=HERE/'results/controls';private=HERE/'private/controls';out.mkdir(parents=True,exist_ok=True);private.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():return
    cohort=load_radiomics_cohort(COHORT);features=load_radiomics_features(FEATURE,cohort).to_numpy()
    rows=[];selections=[];recovery=[];all_risks={}
    for fold,(train,val) in enumerate(cv_splits(cohort)):
        training=cohort.iloc[train];ct=zscore(risk_source(cohort,fold,'ct'),train)
        model,alpha,candidates=fit_probe(features[train],ct[train],'regression',training.event.to_numpy())
        self_risk=model.predict(features)
        selections.append(dict(fold=fold,model='self_ridge',alpha=alpha,candidates=candidates))
        y=Surv.from_arrays(training.event.to_numpy(bool),training.time.to_numpy())
        model,alpha,candidates=fit_probe(features[train],y,'cox',training.event.to_numpy());linear=model.predict(features)
        selections.append(dict(fold=fold,model='dfs_ridge_cox',alpha=alpha,candidates=candidates))
        risks=dict(ct_baseline=ct,self_ridge=self_risk,dfs_ridge_cox=linear)
        for source in ['pa','fusion']:
            risks[source+'_recovery']=np.load(ROOT/f'tests/40_transfer_alignment_stability/private/fold_{fold}/transfer_{source}_ct_recovered_risk.npy')
        for name in ['self_ridge','dfs_ridge_cox','pa_recovery','fusion_recovery']:
            risks[name+'_plus_ct']=.5*(ct+zscore(risks[name],train))
        for split,idx in [('train',train),('val',val)]:
            recovery.append(dict(fold=fold,split=split,r2=r2_score(ct[idx],self_risk[idx]),spearman=spearmanr(ct[idx],self_risk[idx]).statistic,rmse=mean_squared_error(ct[idx],self_risk[idx])**.5))
            for name,r in risks.items():rows.append(dict(fold=fold,model=name,split=split,**metrics(r[idx],cohort.iloc[idx],training)))
        for name,r in risks.items():all_risks.setdefault(name,{})[fold]=r
        np.savez_compressed(private/f'fold_{fold}.npz',**risks)
        print(f'Controls fold{fold} complete',flush=True)
    comparisons=[]
    for name in all_risks:
        if name!='ct_baseline':comparisons.append(dict(model=name,reference='ct_baseline',**paired_interval(cohort,all_risks[name],all_risks['ct_baseline'])))
    for source in ['pa_recovery','fusion_recovery']:
        for reference in ['self_ridge','dfs_ridge_cox']:
            for suffix in ['', '_plus_ct']:
                comparisons.append(dict(model=source+suffix,reference=reference+suffix,**paired_interval(cohort,all_risks[source+suffix],all_risks[reference+suffix])))
    frame=pd.DataFrame(rows);frame.to_csv(out/'fold_metrics.csv',index=False)
    frame.groupby(['model','split'],as_index=False).mean(numeric_only=True).drop(columns='fold').to_csv(out/'summary.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    pd.DataFrame(recovery).to_csv(out/'self_recovery.csv',index=False)
    (out/'selections.json').write_text(json.dumps(selections,indent=2))
    (out/'config.json').write_text(json.dumps(dict(folds=5,patients=721,events=251,alphas=ALPHAS,inner_folds=3,seed=123,average='train-standardized risk equal average; fixed',bootstrap='1000 paired patient resamples per saved fold, conditional on fixed fitted models',sources='test40 unchanged PA/fusion recovered risks and existing CT baseline'),indent=2))
    (out/'completed.json').write_text(json.dumps(dict(folds=5,conditions=9)))


if __name__=='__main__':main()
