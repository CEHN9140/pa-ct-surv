"""Verify all four diagnostics, write one report, and publish only scoped small files."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc
from sksurv.util import Surv
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from common import HERE,COHORT,PA,CT,BASE,pairs
from dataset import cox_batch_sizes


def table(df):
    lines=['| '+' | '.join(df.columns)+' |','|'+'|'.join(['---']*len(df.columns))+'|']
    for _,row in df.iterrows():lines.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def verify(folder,metrics,cohort,fold):
    frames={s:pd.read_csv(folder/f'{s}_predictions.csv',dtype={'case_id':str}) for s in ['train','val']}
    for split,p in frames.items():
        ref=cohort.loc[p.case_id]
        assert np.array_equal(ref.event,p['dfs.status']) and np.allclose(ref.time,p['dfs.month'])
        assert ((ref.split==fold) if split=='val' else (ref.split!=fold)).all()
        assert p.case_id.is_unique
        expected=set(cohort.index[cohort.split==fold] if split=='val' else cohort.index[cohort.split!=fold])
        assert set(p.case_id)==expected
        assert abs(concordance_index_censored(p['dfs.status'].astype(bool),p['dfs.month'],p.risk_score)[0]-metrics[split+'_cindex'])<1e-7
    tr,va=frames['train'],frames['val']
    assert not set(tr.case_id)&set(va.case_id)
    yt=Surv.from_arrays(tr['dfs.status'].astype(bool),tr['dfs.month']);yv=Surv.from_arrays(va['dfs.status'].astype(bool),va['dfs.month'])
    for month in [36,60]:assert abs(cumulative_dynamic_auc(yt,yv,va.risk_score,[month])[0][0]-metrics[f'auc_{month}m'])<1e-7
    return va.case_id.tolist()


def entropy(risks,time,event,temperature):
    result=[];start=0
    order=np.random.default_rng(123).permutation(len(risks))
    for size in cox_batch_sizes(len(order),32):
        idx=order[start:start+size];start+=size
        r=np.asarray(risks)[idx];t=np.asarray(time)[idx];e=np.asarray(event)[idx]
        for i in np.flatnonzero(e):
            rr=r[t>=t[i]]/temperature
            if len(rr)<2:continue
            p=np.exp(rr-rr.max());p/=p.sum()
            result.append(float(-(p*np.log(np.maximum(p,1e-15))).sum()/np.log(len(p))))
    return float(np.mean(result))


def main():
    root=HERE/'results';cohort=pd.read_csv(COHORT,dtype={'ct_id':str}).set_index('ct_id')
    metrics=[];targetrows=[];verified=0
    for head in ['linear','mlp']:
        directory=root/f'meanpool_{head}';assert json.loads((directory/'completed.json').read_text())['folds']==5
        df=pd.read_csv(directory/'metrics.csv').iloc[:5];seen=[]
        for fold in range(5):seen.extend(verify(directory/f'fold_{fold}',df.iloc[fold],cohort,fold));verified+=1
        assert len(seen)==len(set(seen))==721
        metrics.extend(dict(condition=f'meanpool_{head}',**row) for row in df.to_dict('records'))
    for fold in range(5):
        directory=root/f'crossfit_fold_{fold}';assert (directory/'completed.json').exists()
        # Audit strict exclusion for teacher training AND epoch selection.
        proof=json.loads((directory/'patient_splits.json').read_text());raw=pd.read_csv(COHORT)
        tr=set(np.flatnonzero(raw.split.to_numpy()!=fold));allheld=[]
        for item in proof:
            fit,stop,held,refit=map(set,[item['fit'],item['stop'],item['held'],item['refit']])
            assert fit|stop==refit and not fit&stop and not held&refit and held|refit==tr
            allheld.extend(held)
        assert len(allheld)==len(set(allheld))==len(tr)
        df=pd.read_csv(directory/'student_metrics.csv')
        for row in df.to_dict('records'):
            name=row['source']+'_'+row['mode'];verify(directory/name,row,cohort,fold);verified+=1
            metrics.append(dict(condition=name,**row))
        targets=pd.read_csv(directory/'teacher_patient_targets.csv',dtype={'case_id':str})
        ref=cohort.loc[targets.case_id];assert (ref.split!=fold).all() and np.array_equal(ref.event,targets.event) and np.allclose(ref.time,targets.time)
        for source in ['insample','oof']:
            r=targets[source].to_numpy();pair=pairs(r,targets.time,targets.event)
            targetrows.append(dict(fold=fold,source=source,cindex=concordance_index_censored(targets.event.astype(bool),targets.time,r)[0],
                ee_c=pair[pair.type=='EE'].credit.mean(),ec_c=pair[pair.type=='EC'].credit.mean(),risk_sd=np.std(r),
                entropy_T1=entropy(r,targets.time,targets.event,1),entropy_T8=entropy(r,targets.time,targets.event,8)))
        # Entropy of original raw teacher targets: temperature diagnostic without crossfit calibration changes.
        original=pd.read_csv(ROOT/f'results/pact_v8/pact_radiomics/{BASE}_pamtalignk2_w10/fold_{fold}/train_predictions.csv')
        targetrows.append(dict(fold=fold,source='original_raw_teacher',cindex=concordance_index_censored(original['dfs.status'].astype(bool),original['dfs.month'],original.risk_score)[0],
            risk_sd=original.risk_score.std(ddof=0),entropy_T1=entropy(original.risk_score,original['dfs.month'],original['dfs.status'],1),entropy_T8=entropy(original.risk_score,original['dfs.month'],original['dfs.status'],8)))
    frame=pd.DataFrame(metrics);frame.to_csv(root/'all_model_fold_metrics.csv',index=False)
    cols=['train_cindex','val_cindex','auc_36m','auc_60m']
    summary=frame.groupby('condition',as_index=False)[cols].mean()
    abmil=pd.read_csv(ROOT/f'results/pact_v8/pathology/{PA}/metrics.csv').iloc[:5]
    summary=pd.concat([summary,pd.DataFrame([dict(condition='reference_EAGLE_ABMIL',**{k:abmil[k].mean() for k in cols})])],ignore_index=True)
    summary.to_csv(root/'comparison_summary.csv',index=False)
    pd.DataFrame(targetrows).to_csv(root/'teacher_target_quality.csv',index=False)
    pairsroot=root/'pair_audit';assert (pairsroot/'completed.json').exists()
    early=pd.read_csv(pairsroot/'early_late_pair_transitions.csv').groupby(['split','early_epoch','late_epoch','pair_type'],as_index=False).mean(numeric_only=True).drop(columns='fold')
    early.to_csv(root/'early_late_summary.csv',index=False)
    overlap=pd.read_csv(pairsroot/'modality_pair_overlap.csv');overlap_summary=overlap.groupby('pair_type',as_index=False).mean(numeric_only=True).drop(columns='fold')
    fusion=pd.read_csv(pairsroot/'fixed_fusion_metrics.csv')
    assert len(fusion)==5
    ensemble=[]
    for fold in range(5):
        p=pd.read_csv(root/f'crossfit_fold_{fold}/teacher_val_predictions.csv',dtype={'case_id':str});ref=cohort.loc[p.case_id]
        assert (ref.split==fold).all() and np.allclose(ref.time,p['dfs.month']) and np.array_equal(ref.event,p['dfs.status'])
        ensemble.append(dict(fold=fold,cindex=concordance_index_censored(p['dfs.status'].astype(bool),p['dfs.month'],p.risk_score)[0]))
    pd.DataFrame(ensemble).to_csv(root/'crossfit_teacher_ensemble_val.csv',index=False)
    quality=pd.DataFrame(targetrows).groupby('source',as_index=False).mean(numeric_only=True).drop(columns='fold')
    report='# Prognostic signal and teacher-quality diagnostics\n\nAll jobs completed. Same saved v8 cohort, single seed123, validation-selected student/low-capacity epochs; repeated cohort exploration limits confirmation.\n\n## Low-capacity pathology and teacher-target student comparisons\n\n'+table(summary)
    report+='\n\n## Early/late pair transitions\n\n'+table(early)+'\n\nPairs are dependent through shared patients. Corrections/destructions count strict wrong↔correct; tied-score changes are included in net credit but not forced into these categories. This analysis describes risk relationships, not specific tissue biology.\n'
    report+='\n## PA/CT complementarity\n\n'+table(overlap_summary)+'\n\n'+table(fusion)+'\n\nFusion is fixed equal-weight standardized risk, with calibration from each model training predictions. No fusion coefficients were learned. Unimodal checkpoints were validation selected; pair union is an unattainable oracle diagnostic and cannot be called a model upper bound. Complementarity of current predictors does not prove information absent from raw WSI.\n'
    report+='\n## Teacher target quality\n\n'+table(quality)+'\n\n'+table(pd.DataFrame(ensemble))+'\n\nOOF teachers exclude HELD patients from fitting and STOP-based epoch selection. Both target sources use one of the same three inner teachers per patient and corresponding refit-training-only calibration. In-sample targets use a teacher that trained on that patient; OOF uses one that did not. This contrasts target reliability at matched teacher training size; it does not isolate every source of teacher error or prove which knowledge is CT-recoverable. Original raw teacher target entropy is separately reported.\n'
    for mode in ['mse','listwise_kd']:
        a=frame[(frame.source=='insample')&(frame['mode']==mode)].sort_values('fold');b=frame[(frame.source=='oof')&(frame['mode']==mode)].sort_values('fold')
        delta=b.val_cindex.to_numpy()-a.val_cindex.to_numpy()
        report+=f'\nOOF minus matched in-sample {mode}: mean delta C={delta.mean():+.4f}, positive folds={int((delta>0).sum())}/5. This is an exploratory point estimate, not a significance claim.\n'
    report+='\n## Boundaries\n\nNo new feature-alignment loss, backbone, patient labels, or folds were introduced. Low-capacity comparisons cannot prove representation information limits. Teacher targets were calibrated so these students should not be treated as exact replicas of earlier raw-target distillation. The same outer validation remains involved in downstream student selection; no independent test performance is claimed.\n'
    (root/'report.md').write_text(report)
    (root/'verification.json').write_text(json.dumps(dict(verified_model_folds=verified,strict_crossfit_splits_verified=True,cindex_auc_labels_verified=True,new_teacher_fits=30,new_student_fits=20,low_capacity_fits=10),indent=2))
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():raise RuntimeError('Unrelated staged changes; push withheld')
    selected=[]
    for p in HERE.rglob('*'):
        if not p.is_file() or p.stat().st_size>1024*1024:continue
        if any(part in {'checkpoints','__pycache__'} for part in p.parts):continue
        if p.suffix not in {'.py','.md','.csv','.json','.log','.yaml'}:continue
        if any(word in p.name for word in ['prediction','patient_targets','patient_splits','suite.log']):continue
        selected.append(str(p.relative_to(ROOT)))
    subprocess.run(['git','add','-f','--',*selected],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Add cross-fitted teacher target quality and prognostic pair audits'],cwd=ROOT,check=True)
    subprocess.run(['git','push','origin','main'],cwd=ROOT,check=True,timeout=180)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (HERE/'publication.json').write_text(json.dumps(dict(pushed=True,commit=commit,files=len(selected)),indent=2));print('Verified and pushed '+commit,flush=True)


if __name__=='__main__':main()
