"""Verify all completed interventions and publish one scoped diagnostic report."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
import yaml
import joblib
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc
from sksurv.util import Surv
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from run import ARMS
from models import AdaptiveTeacher
from dataset import load_radiomics_cohort,load_radiomics_features,load_path_feature


def pair_score(r,t,e,kind):
    r=np.asarray(r);t=np.asarray(t);e=np.asarray(e,dtype=bool)
    mask=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:]))
    if kind=='EE':mask &=e[None,:]
    elif kind=='EC':mask &=~e[None,:]
    elif kind=='EE_gap24':mask &=e[None,:]&((t[None,:]-t[:,None])>24)
    d=(r[:,None]-r[None,:])[mask]
    return float(((d>1e-8)+.5*(abs(d)<=1e-8)).mean()) if len(d) else np.nan


def table(df):
    lines=['| '+' | '.join(df.columns)+' |','|'+'|'.join(['---']*len(df.columns))+'|']
    for _,row in df.iterrows():lines.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def main():
    torch.set_num_threads(1);root=HERE/'results'
    cohort=load_radiomics_cohort(ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv');ctref=cohort.set_index('case_id');paref=cohort.set_index('pa_id')
    rows=[];gradrows=[]
    for arm in ARMS:
        folder=root/arm;assert json.loads((folder/'completed.json').read_text())['folds']==5
        m=pd.read_csv(folder/'metrics.csv').iloc[:5];seen=[]
        for fold in range(5):
            frames={s:pd.read_csv(folder/f'fold_{fold}/{s}_predictions.csv',dtype={'case_id':str}) for s in ['train','val']}
            ref=paref if arm.startswith('pa_') else ctref
            for split,p in frames.items():
                target=ref.loc[p.case_id]
                expected=set(ref.index[ref.split==fold] if split=='val' else ref.index[ref.split!=fold])
                assert set(p.case_id)==expected and p.case_id.is_unique
                assert np.array_equal(target.event,p['dfs.status']) and np.allclose(target.time,p['dfs.month'])
                ci=concordance_index_censored(p['dfs.status'].astype(bool),p['dfs.month'],p.risk_score)[0]
                assert abs(ci-m.iloc[fold][split+'_cindex'])<1e-7
            tr,va=frames['train'],frames['val'];seen.extend(va.case_id)
            yt=Surv.from_arrays(tr['dfs.status'].astype(bool),tr['dfs.month']);yv=Surv.from_arrays(va['dfs.status'].astype(bool),va['dfs.month'])
            for month in [36,60]:assert abs(cumulative_dynamic_auc(yt,yv,va.risk_score,[month])[0][0]-m.iloc[fold][f'auc_{month}m'])<1e-7
            row=dict(arm=arm,fold=fold,**{k:m.iloc[fold][k] for k in ['train_cindex','val_cindex','auc_36m','auc_60m']})
            for split,p in frames.items():
                for kind in ['EE','EC','EE_gap24']:row[f'{split}_{kind}']=pair_score(p.risk_score,p['dfs.month'],p['dfs.status'],kind)
            rows.append(row)
            if arm.startswith('kd_'):
                d=pd.read_csv(HERE/f'checkpoints/{arm}/fold_{fold}/gradient_entropy_diagnostics.csv')
                assert len(d)>0 and np.isfinite(d[['kd_parameter_grad','cox_parameter_grad','kd_risk_grad','cox_risk_grad']]).all().all()
                means=d.mean(numeric_only=True).to_dict();means.update(arm=arm,fold=fold,weighted_kd_to_cox_grad=10*d.kd_parameter_grad.mean()/max(d.cox_parameter_grad.mean(),1e-12))
                gradrows.append(means)
        assert len(seen)==len(set(seen))==721
    metrics=pd.DataFrame(rows);metrics.to_csv(root/'all_fold_metrics.csv',index=False)
    summary=metrics.groupby('arm',as_index=False).mean(numeric_only=True).drop(columns='fold');summary.to_csv(root/'comparison_summary.csv',index=False)
    grads=pd.DataFrame(gradrows);grads.to_csv(root/'gradient_entropy_fold_summary.csv',index=False)
    gradmean=grads.groupby('arm',as_index=False).mean(numeric_only=True).drop(columns=['fold','update']);gradmean.to_csv(root/'gradient_entropy_summary.csv',index=False)
    # Gate values only from actual paired validation patients at selected checkpoints.
    features=load_radiomics_features('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv',cohort)
    bags=[load_path_feature(p,1280) for p in cohort.pa_path];gate_rows=[]
    device=torch.device('cuda:0')
    for arm in ['teacher_equal','teacher_adaptive']:
        for fold in range(5):
            folder=HERE/f'checkpoints/{arm}/fold_{fold}';cfg=yaml.safe_load((folder/'model_config.yaml').read_text())
            model=AdaptiveTeacher(**cfg,adaptive=arm.endswith('adaptive')).to(device).eval();model.load_state_dict(torch.load(folder/'best_model.pth',map_location=device,weights_only=True))
            ct=torch.tensor(joblib.load(folder/'preprocessor.joblib').transform(features),dtype=torch.float32,device=device)
            values=[]
            with torch.no_grad():
                for i in np.flatnonzero(cohort.split.to_numpy()==fold):
                    model(ct[i:i+1],bags[i].unsqueeze(0).to(device));values.append(float(model.last_gate))
            gate_rows.append(dict(arm=arm,fold=fold,mean=np.mean(values),sd=np.std(values),p10=np.quantile(values,.1),p90=np.quantile(values,.9)))
    gates=pd.DataFrame(gate_rows);gates.to_csv(root/'gate_fold_summary.csv',index=False)
    report='# EE supervision, adaptive fusion and temperature diagnostics\n\nCompleted all50 new model folds on saved v8 data. Single seed123; each validation fold selects epoch and this cohort has been repeatedly explored. Changes are exploratory, not independent confirmation.\n\n## Matched predictions\n\n'+table(summary)
    for weight in ['0.1','1']:
        a=metrics[metrics.arm=='pa_ee0'].sort_values('fold');b=metrics[metrics.arm==f'pa_ee{weight}'].sort_values('fold')
        report+=f'\nEE weight{weight} minus Cox: delta overall C={(b.val_cindex.to_numpy()-a.val_cindex.to_numpy()).mean():+.4f}; delta EE={(b.val_EE.to_numpy()-a.val_EE.to_numpy()).mean():+.4f}; delta EC={(b.val_EC.to_numpy()-a.val_EC.to_numpy()).mean():+.4f}.\n'
    fixed=metrics[metrics.arm=='teacher_equal'].sort_values('fold');adaptive=metrics[metrics.arm=='teacher_adaptive'].sort_values('fold')
    report+=f'\nAdaptive minus jointly trained equal weighting: delta C={(adaptive.val_cindex.to_numpy()-fixed.val_cindex.to_numpy()).mean():+.4f}.\n'
    fusion=pd.read_csv(ROOT/'tests/37_prognostic_signal_audit/results/pair_audit/fixed_fusion_metrics.csv')
    report+=f'\nHistorical fixed fusion of independently trained unimodal risks: C={fusion.fusion_cindex.mean():.4f}. This is a comparison baseline only. New teachers never initialize from these unimodal checkpoints.\n'
    report+='\n## Temperature entropy and gradient measurements\n\n'+table(gradmean)+'\n\nThese are actual training-update gradients before the final combined backward, unweighted KD norms and a separately reported10x-weighted KD/Cox norm ratio. Autograd diagnostics do not modify gradients or consume forward randomness (tested). T² is retained. Gradients and entropy are averaged over each selected run trajectory, whose lengths differ through early stopping; they do not alone establish a causal temperature mechanism. Near-uniform probabilities do not imply loss of all information under T² scaling.\n'
    report+='\n## Gate behavior\n\n'+table(gates)+'\n\nGate is the CT-guided risk coefficient. It is not calibrated modality reliability or a biological explanation. Branch risk offset/scale can affect its interpretation. Both branches and attention train jointly with fused Cox only. Fixed/adaptive models share initial weights and initial gate0.5.\n'
    report+='\n## Scope and interpretation\n\nEE ranking loss averages softplus(r_later-r_earlier) over strictly ordered event/event pairs in the current32-patient Cox group; same-time event pairs and censored patients are excluded from this auxiliary term. No-event/no-EE groups receive zero auxiliary loss. Batch EEGroups remain patient-dependent and do not provide independent pair supervision. Training/validation diagnostic loss in the PA trainer includes Cox+weightedEE; final reported loss uses Cox and model selection always uses C-index. Improvements can support a useful training change but do not prove Cox alone is the root cause or UNI feature information limits.\n\nAdaptive teacher retains pathology queries and CT K/V, using guided CT risk and pathology risk with patient-dependent weights instead of final feature concatenation. This changes the prediction head relative to the historical teacher; the within-suite equal-weight teacher is the matched comparison. No alignment losses or project unimodal initialization.\n'
    (root/'report.md').write_text(report)
    (root/'verification.json').write_text(json.dumps(dict(verified_folds=50,cindex_and_auc_recomputed=True,labels_splits_checked=True,unique_val_patients_each=721),indent=2))
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():raise RuntimeError('Unrelated staged files; publication withheld')
    files=[]
    for p in HERE.rglob('*'):
        if not p.is_file() or p.stat().st_size>1024*1024:continue
        if 'checkpoints' in p.parts or '__pycache__' in p.parts:continue
        if p.suffix not in {'.py','.md','.csv','.json','.yaml','.log'}:continue
        if 'prediction' in p.name or p.name=='suite.log':continue
        files.append(str(p.relative_to(ROOT)))
    subprocess.run(['git','add','-f','--',*files],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Add matched EE supervision adaptive fusion and KD temperature diagnostics'],cwd=ROOT,check=True)
    subprocess.run(['git','push','origin','main'],cwd=ROOT,check=True,timeout=180)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (HERE/'publication.json').write_text(json.dumps(dict(pushed=True,commit=commit,files=len(files)),indent=2));print('Verified and pushed '+commit,flush=True)


if __name__=='__main__':main()
