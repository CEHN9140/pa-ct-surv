"""Verify completed compatible studies, report branches/conflicts, publish small artifacts."""
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc
from sksurv.util import Surv
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from run import ARMS,COHORT


def score(frame):return concordance_index_censored(frame['dfs.status'].astype(bool),frame['dfs.month'],frame.risk_score)[0]


def subtype(frame,kind):
    r=frame.risk_score.to_numpy();t=frame['dfs.month'].to_numpy();e=frame['dfs.status'].to_numpy(bool)
    mask=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:]))
    mask &= e[None,:] if kind=='EE' else ~e[None,:]
    d=(r[:,None]-r[None,:])[mask]
    return float(((d>1e-8)+.5*(abs(d)<=1e-8)).mean())


def table(df):
    out=['| '+' | '.join(df.columns)+' |','|'+'|'.join(['---']*len(df.columns))+'|']
    for _,row in df.iterrows():out.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(out)


def main():
    # Explicitly authorized warm-start diagnostics must finish before publication.
    while True:
        state=HERE/'warm_status.json'
        try:jobs=json.loads(state.read_text()) if state.exists() else []
        except json.JSONDecodeError:jobs=[]
        if any(j['status']=='failed' for j in jobs):raise RuntimeError('Warm diagnostic failed; no publication')
        if len(jobs)==5 and all(j['status']=='complete' for j in jobs):break
        time.sleep(5)
    warm=['joint_warm_initial','joint_warm_c','joint_warm_d']
    for arm in warm:
        folder=HERE/'results'/arm
        metrics=pd.DataFrame([json.loads((folder/f'fold_{f}/metrics.json').read_text()) for f in range(5)])
        metrics.to_csv(folder/'metrics.csv',index=False)
        (folder/'completed.json').write_text(json.dumps(dict(folds=5,diagnostic_only=True,explicit_user_authorization=True)))
    root=HERE/'results';cohort=pd.read_csv(COHORT,dtype={'ct_id':str}).set_index('ct_id');rows=[];branches=[];conflicts=[]
    for arm in [*ARMS,*warm]:
        folder=root/arm;assert json.loads((folder/'completed.json').read_text())['folds']==5
        metrics=pd.read_csv(folder/'metrics.csv').iloc[:5];seen=[]
        for fold in range(5):
            frames={s:pd.read_csv(folder/f'fold_{fold}/{s}_predictions.csv',dtype={'case_id':str}) for s in ['train','val']}
            for split,p in frames.items():
                ref=cohort.loc[p.case_id];expected=set(cohort.index[cohort.split==fold] if split=='val' else cohort.index[cohort.split!=fold])
                assert set(p.case_id)==expected and p.case_id.is_unique
                assert np.array_equal(ref.event,p['dfs.status']) and np.allclose(ref.time,p['dfs.month'])
                assert abs(score(p)-metrics.iloc[fold][split+'_cindex'])<1e-7
            tr,va=frames['train'],frames['val'];seen.extend(va.case_id)
            yt=Surv.from_arrays(tr['dfs.status'].astype(bool),tr['dfs.month']);yv=Surv.from_arrays(va['dfs.status'].astype(bool),va['dfs.month'])
            for month in [36,60]:assert abs(cumulative_dynamic_auc(yt,yv,va.risk_score,[month])[0][0]-metrics.iloc[fold][f'auc_{month}m'])<1e-7
            row=dict(arm=arm,fold=fold,**{k:metrics.iloc[fold][k] for k in ['train_cindex','val_cindex','auc_36m','auc_60m']},val_EE=subtype(va,'EE'),val_EC=subtype(va,'EC'));rows.append(row)
            if arm.startswith('joint_'):
                for split in ['train','val']:
                    p=pd.read_csv(folder/f'fold_{fold}/pa_{split}_predictions.csv',dtype={'case_id':str});c=pd.read_csv(folder/f'fold_{fold}/ct_{split}_predictions.csv',dtype={'case_id':str})
                    assert np.array_equal(p.case_id,c.case_id)
                    branches.append(dict(arm=arm,fold=fold,split=split,pa_c=score(p),ct_c=score(c),pa_EE=subtype(p,'EE'),ct_EE=subtype(c,'EE'),pa_EC=subtype(p,'EC'),ct_EC=subtype(c,'EC'),risk_spearman=p.risk_score.corr(c.risk_score,method='spearman')))
            else:
                d=pd.read_csv(HERE/f'checkpoints/{arm}/fold_{fold}/gradient_conflicts.csv')
                for stage,part in d.groupby('stage',observed=True):
                    conflicts.append(dict(arm=arm,fold=fold,stage=stage,cosine=part.cosine.mean(),negative_fraction=part.conflict.mean(),cox_norm=part.cox_norm.mean(),kd_norm=part.kd_norm.mean()))
        assert len(seen)==len(set(seen))==721
    pd.DataFrame(rows).to_csv(root/'all_fold_metrics.csv',index=False)
    summary=pd.DataFrame(rows).groupby('arm',as_index=False).mean(numeric_only=True).drop(columns='fold');summary.to_csv(root/'comparison_summary.csv',index=False)
    branch=pd.DataFrame(branches);branch.to_csv(root/'branch_fold_metrics.csv',index=False)
    branchmean=branch.groupby(['arm','split'],as_index=False).mean(numeric_only=True).drop(columns='fold');branchmean.to_csv(root/'branch_summary.csv',index=False)
    cf=pd.DataFrame(conflicts);cf.to_csv(root/'gradient_conflict_folds.csv',index=False)
    cm=cf.groupby(['arm','stage'],as_index=False).mean(numeric_only=True).drop(columns='fold');cm.to_csv(root/'gradient_conflict_summary.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=HERE/'visualizations';plots.mkdir(exist_ok=True)
    for name,frame in [('model_metrics',summary.set_index('arm')[['val_cindex','auc_36m','auc_60m','val_EE','val_EC']]),('gradient_conflict',cm.pivot(index='arm',columns='stage',values='negative_fraction').reindex(columns=['early','middle','late'])),('branch_validation',branchmean[branchmean.split=='val'].set_index('arm')[['pa_c','ct_c','pa_EE','ct_EE']])]:
        fig,ax=plt.subplots(figsize=(9,max(3,len(frame)*.45)))
        im=ax.imshow(frame.to_numpy(float),aspect='auto',cmap='viridis');ax.set_xticks(range(len(frame.columns)),frame.columns,rotation=25,ha='right');ax.set_yticks(range(len(frame)),frame.index)
        for i in range(len(frame)):
            for j in range(len(frame.columns)):ax.text(j,i,f'{frame.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white')
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(plots/f'{name}_heatmap.png',dpi=180);plt.close(fig)
    report='# Joint training preservation and teacher-source transfer\n\nAll studies completed. The user explicitly authorized C/D only as diagnostic controls. joint_warm_initial/C/D use unimodal weights newly trained within each outer training fold; their epoch budgets use internal FIT/STOP only, not outer validation. These diagnostic warm-start arms are not the proposed method. All other teacher/student runs initialize anew.\n\n## Prediction results\n\n'+table(summary)
    fusion_reference=pd.read_csv(ROOT/'tests/37_prognostic_signal_audit/results/pair_audit/fixed_fusion_metrics.csv')
    report+=f'\nHistorical independently trained PA/CT equal-risk baseline: C={fusion_reference.fusion_cindex.mean():.4f}. It is a comparison only and does not initialize these teachers.\n'
    report+='\n\n## Independent branch preservation\n\n'+table(branchmean)+'\n\nBoth PA and CT risks are independent input branches; the optional cross residual is separate. Calibration buffers use only full training predictions and refresh before/after each epoch without consuming training RNG. Fixed averaging refers to standardized branch risks. Auxiliary coefficients0.3 are fixed, not validation tuned. Zero residual starts exactly at the contemporaneous random-initialized base risk fusion; it does not start at the trained unimodal baseline performance.\n'
    report+='\n## Cox/KD gradient direction\n\n'+table(cm)+'\n\nUnweighted gradient cosine and negative fraction are measured per training update at common network parameters. Positive lambda does not change cosine sign. Zero-norm cases are undefined. Stage bins are relative thirds of each run update count, not aligned patient exposures. A negative training gradient cosine alone does not establish damage to validation generalization.\n'
    report+='\n## Teacher sources\n\nCT/PA/independent-risk-average/PAMT-cross source targets are in-sample predictions from their matching outer training fold. Each source is calibrated to training mean0/SD1; average source first combines separately standardized PA/CT risks, then standardizes the combined training target. Thus earlier raw-target students are not exact matched controls. Teacher selection used historical outer validation, so this remains exploratory and does not resolve all target leakage/selection questions. Distillation gradients transmit output knowledge only; no hidden-feature alignment is introduced. Student weights initialize anew, even for CT self-distillation.\n\nAll v8 hyperparameters remain fixed: seed123, Adam1e-4/WD5e-4/dropout.25,32 merged-tail groups,30epochs/patience10. Joint teacher uses vectorized patient groups32; historical PA baseline trained one patient at a time before group loss, so exact stochastic trajectories differ.\n'
    (root/'report.md').write_text(report);(root/'verification.json').write_text(json.dumps(dict(verified_model_folds=70,warm_unimodal_fits=20,warm_diagnostics_explicitly_authorized=True,cindex_auc_labels_verified=True,unique_validation_patients_each=721),indent=2))
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():raise RuntimeError('Unrelated staged files; push withheld')
    files=[]
    for p in HERE.rglob('*'):
        if not p.is_file() or p.stat().st_size>1024*1024 or 'checkpoints' in p.parts or '__pycache__' in p.parts:continue
        if p.suffix not in {'.py','.md','.csv','.json','.yaml'}:continue
        if 'prediction' in p.name or p.name=='suite.log':continue
        files.append(str(p.relative_to(ROOT)))
    subprocess.run(['git','add','-f','--',*files],cwd=ROOT,check=True);subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Add independent-branch joint training and teacher-source transfer diagnostics'],cwd=ROOT,check=True)
    subprocess.run(['git','push','origin','main'],cwd=ROOT,check=True,timeout=180)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();(HERE/'publication.json').write_text(json.dumps(dict(pushed=True,commit=commit,files=len(files)),indent=2));print('Verified and pushed '+commit,flush=True)


if __name__=='__main__':main()
