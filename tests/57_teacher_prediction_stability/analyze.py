"""Paired, within-fold diagnostics of all144 frozen teacher predictions."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored
from metrics import comparable,outcomes,spearman_matrix,pair_behavior,correction_counts,summarize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
GRID=ROOT/'tests/56_full_teacher_grid'
COHORT=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'
BASE='full_p25_k2_w10'
GROUPS=['Overall','EE','EC','EE_gap_gt24']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p,value):
    Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))


def run():
    assert json.loads((GRID/'verification.json').read_text())['complete']
    jobs=json.loads((GRID/'jobs.json').read_text());names=[j['name'] for j in jobs]
    assert len(names)==len(set(names))==144
    base=names.index(BASE);upper=np.triu_indices(144,1);offdiag=~np.eye(144,dtype=bool)
    cohort=pd.read_csv(COHORT,dtype={'ct_id':str,'pa_id':str})
    assert len(cohort)==721 and cohort.event.sum()==251 and cohort.ct_id.is_unique
    private=HERE/'private';private.mkdir(exist_ok=True)
    config=GRID/'teacher_rankings.csv';catalog=pd.read_csv(config)
    catalog=catalog.set_index('name').loc[names].reset_index()
    catalog[['name','patches','topk','pamt','reused','results','val_cindex']].to_csv(HERE/'model_catalog.csv',index=False)
    provenance=[];fold_rows=[];corr_rows=[];distributions=[];consensus=[];hist=[];patient_rows=[]
    correlations=[];matrices={g:{} for g in GROUPS}
    pair_counts={g:0 for g in GROUPS}
    for fold in range(5):
        ref=cohort[cohort.split.eq(fold)].sort_values('ct_id').set_index('ct_id')
        risks=[]
        for job in jobs:
            folder=Path(job['results']);p=folder/f'fold_{fold}/val_predictions.csv'
            frame=pd.read_csv(p,dtype={'case_id':str})
            assert frame.case_id.is_unique and set(frame.case_id)==set(ref.index)
            frame=frame.set_index('case_id').loc[ref.index]
            assert np.array_equal(frame['dfs.status'],ref.event) and np.allclose(frame['dfs.month'],ref.time)
            r=frame.risk_score.to_numpy(dtype=float);assert np.isfinite(r).all()
            risks.append(r)
            provenance.append(dict(configuration=job['name'],fold=fold,prediction_sha256=sha(p),
                                   config_sha256=sha(folder/'run_config.yaml')))
        risks=np.stack(risks)
        time_values=ref.time.to_numpy();events=ref.event.to_numpy(dtype=bool)
        rho=spearman_matrix(risks);correlations.append(rho)
        distributions.append(dict(fold=str(fold),stratum='Patients',metric='spearman',**summarize(rho[upper])))
        i,j=comparable(time_values,events);code=outcomes(risks,i,j)
        masks={'Overall':np.ones(len(i),dtype=bool),'EE':events[j],'EC':~events[j],
               'EE_gap_gt24':events[j]&((time_values[j]-time_values[i])>24.)}
        assert np.array_equal(masks['EE']|masks['EC'],masks['Overall'])
        buffers={'spearman':rho}
        for group,mask in masks.items():
            a,b=i[mask],j[mask];subset=code[:,mask];n=len(a);pair_counts[group]+=n
            behavior=pair_behavior(subset)
            correction=correction_counts(subset,base)
            credit=(subset.astype(float)+1)/2
            for metric,values in behavior.items():
                matrices[group].setdefault(metric,[]).append(values)
                values_for_stats=values[offdiag] if metric=='error_conditional' else values[upper]
                distributions.append(dict(fold=str(fold),stratum=group,metric=metric,**summarize(values_for_stats)))
                buffers[group+'_'+metric]=values
            for m,name in enumerate(names):
                row=dict(configuration=name,fold=fold,stratum=group,pairs=n,
                    correct=int((subset[m]==1).sum()),wrong=int((subset[m]==-1).sum()),
                    tied=int((subset[m]==0).sum()),cindex=float(credit[m].mean()),risk_sd=float(risks[m].std()),
                    spearman_vs_default=float(rho[m,base]))
                fold_rows.append(row)
                corr_rows.append(dict(configuration=name,fold=fold,stratum=group,pairs=n,
                    **{k:float(v[m]) for k,v in correction.items()},
                    error_jaccard_vs_default=float(behavior['error_jaccard'][m,base]),
                    opposite_order_vs_default=float(behavior['opposite_order'][m,base])))
                if group=='Overall':
                    actual=concordance_index_censored(events,time_values,risks[m])[0]
                    assert np.isclose(actual,row['cindex'],atol=1e-12,rtol=0)
                    saved=pd.read_csv(Path(jobs[m]['results'])/'metrics.csv')
                    expected=float(saved[saved.fold.astype(str).eq(str(fold))].val_cindex.iloc[0])
                    assert np.isclose(actual,expected,atol=1e-7,rtol=0)
            freq=(subset==-1).mean(0);good=(subset==1).mean(0)
            consensus.append(dict(fold=fold,stratum=group,pairs=n,always_wrong=int((freq==1).sum()),
                wrong_ge80=int((freq>=.8).sum()),wrong_ge90=int((freq>=.9).sum()),
                always_correct=int((good==1).sum()),at_least_one_wrong=int((freq>0).sum()),
                mixed_correct_wrong=int((((subset==-1).any(0))&((subset==1).any(0))).sum())))
            bins=np.array([0,.000000001,.1,.2,.3,.4,.5,.6,.7,.8,.9,.999999999,1.000000001])
            counts,_=np.histogram(freq,bins)
            for left,right,count in zip(bins[:-1],bins[1:],counts):
                hist.append(dict(fold=fold,stratum=group,lower=float(left),upper=float(right),pairs=int(count)))
            pd.DataFrame(dict(event_patient_id=ref.index.to_numpy()[a],comparator_patient_id=ref.index.to_numpy()[b],
                time_gap=time_values[b]-time_values[a],wrong_fraction=freq,correct_fraction=good)).to_csv(
                    private/f'fold_{fold}_{group}_pair_difficulty.csv',index=False)
            incident=np.zeros((len(a),len(ref)),dtype=np.float64)
            incident[np.arange(len(a)),a]=1;incident[np.arange(len(a)),b]=1
            degree=incident.sum(0);errors=(subset==-1).astype(float)@incident
            error_rate=np.divide(errors,degree,out=np.full_like(errors,np.nan),where=degree>0)
            for patient in np.flatnonzero(degree):
                patient_rows.append(dict(patient_id=ref.index[patient],fold=fold,stratum=group,
                    comparable_pairs=int(degree[patient]),mean_error_rate=float(error_rate[:,patient].mean()),
                    min_error_rate=float(error_rate[:,patient].min()),max_error_rate=float(error_rate[:,patient].max()),
                    sd_error_rate=float(error_rate[:,patient].std())))
        np.savez_compressed(private/f'fold_{fold}_risk_and_outcomes.npz',
            risks=risks,patient_ids=ref.index.to_numpy(dtype=str),time=time_values,event=events,i=i,j=j,outcome=code)
        np.savez_compressed(private/f'fold_{fold}_behavior.npz',**buffers)
        print(f'Fold{fold}: verified144 models, {len(ref)} patients, {len(i)} comparable pairs',flush=True)
    def save_matrix(filename,array):
        pd.DataFrame(array,index=names,columns=names).to_csv(HERE/filename,index_label='configuration',float_format='%.6f')
    mean_rho=np.mean(correlations,axis=0);save_matrix('spearman_fold_mean.csv',mean_rho)
    distributions.append(dict(fold='mean_of_folds',stratum='Patients',metric='spearman',**summarize(mean_rho[upper])))
    for group in GROUPS:
        for metric,stack in matrices[group].items():
            mean=np.mean(stack,axis=0)
            v=mean[offdiag] if metric=='error_conditional' else mean[upper]
            distributions.append(dict(fold='mean_of_folds',stratum=group,metric=metric,**summarize(v)))
            if metric=='error_jaccard' and group in ['Overall','EE','EC']:
                save_matrix(f'error_jaccard_{group}_fold_mean.csv',mean)
            if metric=='opposite_order' and group=='Overall':save_matrix('opposite_order_fold_mean.csv',mean)
    pd.DataFrame(distributions).to_csv(HERE/'pairwise_distributions.csv',index=False)
    f=pd.DataFrame(fold_rows);f.to_csv(HERE/'fold_model_metrics.csv',index=False)
    c=pd.DataFrame(corr_rows);c.to_csv(HERE/'default_corrections_by_fold.csv',index=False)
    avg=f.groupby(['configuration','stratum']).agg(cindex_mean=('cindex','mean'),cindex_std=('cindex','std'),
        correct=('correct','sum'),wrong=('wrong','sum'),tied=('tied','sum'),pairs=('pairs','sum'),
        spearman_vs_default_mean=('spearman_vs_default','mean')).reset_index()
    avg['pair_weighted_cindex']=(avg.correct+.5*avg.tied)/avg.pairs
    avg.to_csv(HERE/'model_subgroup_summary.csv',index=False)
    gain=c.groupby(['configuration','stratum']).agg(corrected=('corrected','sum'),destroyed=('destroyed','sum'),
        tie_gain=('tie_gain','sum'),tie_loss=('tie_loss','sum'),net_credit=('net_credit','sum'),
        delta_cindex_mean=('delta_cindex','mean'),error_jaccard_mean=('error_jaccard_vs_default','mean'),
        opposite_order_mean=('opposite_order_vs_default','mean')).reset_index()
    gain.to_csv(HERE/'default_corrections_summary.csv',index=False)
    totals=pd.DataFrame(consensus).groupby('stratum').sum(numeric_only=True).drop(columns='fold').reset_index()
    for key in ['always_wrong','wrong_ge80','wrong_ge90','always_correct','mixed_correct_wrong']:
        totals[key+'_fraction']=totals[key]/totals.pairs
    totals.to_csv(HERE/'consensus_error_summary.csv',index=False)
    pd.DataFrame(consensus).to_csv(HERE/'consensus_error_by_fold.csv',index=False)
    pd.DataFrame(hist).to_csv(HERE/'error_frequency_histogram.csv',index=False)
    patients=pd.DataFrame(patient_rows);patients.to_csv(private/'patient_difficulty.csv',index=False)
    summaries=[]
    for group in GROUPS:
        p=patients[patients.stratum.eq(group)]
        for key in ['mean_error_rate','sd_error_rate','min_error_rate','max_error_rate']:
            summaries.append(dict(stratum=group,metric=key,**summarize(p[key])))
    pd.DataFrame(summaries).to_csv(HERE/'patient_difficulty_summary.csv',index=False)
    dump(HERE/'provenance.json',dict(cohort_sha256=sha(COHORT),grid_jobs_sha256=sha(GRID/'jobs.json'),
        source_validation_predictions=provenance,source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}))
    dump(HERE/'analysis_summary.json',dict(models=144,folds=5,patients=721,events=251,
        model_pairs_per_fold=144*143//2,baseline=BASE,
        grid_mean_cindex=float(catalog.val_cindex.mean()),zero_pamt_mean_cindex=float(catalog[catalog.pamt==0].val_cindex.mean()),
        pair_counts=pair_counts,exploratory=True,training_performed=False))
    dump(HERE/'verification.json',dict(complete=True,models=144,validation_predictions=144*721,
        fold_model_cindexes_recomputed=720,harrell_pair_credit_verified=True,
        risk_ties_credit=.5,risk_tolerance=1e-8,no_cross_fold_raw_risk_comparisons=True,
        identity_and_labels_verified=True,no_retraining=True,private_patient_outputs_excluded_from_publication=True))


if __name__=='__main__':run()
