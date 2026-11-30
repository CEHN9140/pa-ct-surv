"""Recompute finished results, build an evidence-bounded report, then scoped push."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored,cumulative_dynamic_auc
from sksurv.util import Surv
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
from run_arm import ARMS


def table(frame):
    columns=list(frame.columns)
    lines=['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']
    for _,row in frame.iterrows():lines.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)


def main():
    result=HERE/'results';rows=[];verified=0
    cohort=pd.read_csv(ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv',dtype={'ct_id':str}).set_index('ct_id')
    for arm in ARMS:
        folder=result/arm
        if json.loads((folder/'completed.json').read_text())['folds']!=5:raise RuntimeError('Incomplete '+arm)
        metrics=pd.read_csv(folder/'metrics.csv').iloc[:5];seen=[]
        for fold in range(5):
            frames={s:pd.read_csv(folder/f'fold_{fold}/{s}_predictions.csv',dtype={'case_id':str}) for s in ['train','val']}
            for split,p in frames.items():
                ref=cohort.loc[p.case_id]
                assert np.array_equal(ref.event,p['dfs.status']) and np.allclose(ref.time,p['dfs.month'])
                assert ((ref.split==fold) if split=='val' else (ref.split!=fold)).all()
                assert abs(concordance_index_censored(p['dfs.status'].astype(bool),p['dfs.month'],p.risk_score)[0]-metrics.iloc[fold][split+'_cindex'])<1e-7
                if split=='val':seen.extend(p.case_id)
            tr,va=frames['train'],frames['val']
            yt=Surv.from_arrays(tr['dfs.status'].astype(bool),tr['dfs.month']);yv=Surv.from_arrays(va['dfs.status'].astype(bool),va['dfs.month'])
            for month in [36,60]:assert abs(cumulative_dynamic_auc(yt,yv,va.risk_score,[month])[0][0]-metrics.iloc[fold][f'auc_{month}m'])<1e-7
            verified+=1
        assert len(seen)==len(set(seen))==721
        rows.append(dict(model=arm,**{k:metrics[k].mean() for k in ['train_cindex','val_cindex','auc_36m','auc_60m']}))
    refs={
        'UNI_full_PA':ROOT/'results/pact_v8/pathology/trident_uni_raw_full_cv5_roi64_abmil_cox_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4',
        'group_patch_query_teacher':ROOT/'tests/33_cluster_conditioned_teacher/results/uni_cluster8_each25_radiomics_groupfusion_v8_seed123_cuda_fulleval',
        'cosine_softmax':ROOT/'tests/34_radiomics_ot_v8/results/eagle_top25_radiomics_cosine_softmax_eps0.1_cox_v8_seed123',
        'balanced_ot':ROOT/'tests/34_radiomics_ot_v8/results/eagle_top25_radiomics_cosine_ot_eps0.1_cox_v8_seed123',
        'student_KL32_T8':ROOT/'results/pact_v8/ct_student_radiomics/radiomics_pamtw10_teacher_deepsurv_listwise_kd_akd10_lr1e-4_seed123_t8',
        'student_MSE32':ROOT/'results/pact_v8/ct_student_radiomics/radiomics_pamtw10_teacher_deepsurv_mse_akd10_lr1e-4_seed123'}
    for name,folder in refs.items():
        m=pd.read_csv(folder/'metrics.csv').iloc[:5]
        rows.append(dict(model=name,**{k:m[k].mean() for k in ['train_cindex','val_cindex','auc_36m','auc_60m']}))
    summary=pd.DataFrame(rows);summary.to_csv(result/'comparison_summary.csv',index=False)
    ex=result/'existing_analysis'
    if not (ex/'completed.json').exists():raise RuntimeError('Missing read-only diagnostics')
    early=pd.read_csv(ex/'early_summary.csv').groupby('split',as_index=False).mean(numeric_only=True).drop(columns='fold')
    query=pd.read_csv(ex/'query_fold_summary.csv').groupby('model',as_index=False).mean(numeric_only=True).drop(columns='fold')
    permutation=pd.read_csv(ex/'ct_permutation_summary.csv').groupby('model',as_index=False).mean(numeric_only=True).drop(columns=['fold','repeat'])
    query.to_csv(ex/'query_summary.csv',index=False);permutation.to_csv(ex/'ct_permutation_mean.csv',index=False)
    text='# Integrated mechanism analysis\n\nAll new training completed on the saved v8 five folds. Single seed123, outer validation selects epoch. These are exploratory internally selected comparisons, not independent proof of improvement.\n\n## Training comparisons\n\n'+table(summary)
    text+='\n\n## Epoch0 and early/late fixed-model learning\n\n'+table(early)+'\n\nFull trajectories include epoch1 updates1/2/4/8/12/end and every later epoch. High random-head Epoch0 performance is not proof of a causal prognostic feature.\n'
    text+='\n## Query-space diagnostics\n\n'+table(query)+'\n\nCosines are descriptive, not tissue labels. The logged dot-logit SD is a counterfactual raw projected dot-product statistic for normalized readers; it is not their actual cosine/epsilon logit scale. High query similarity alone does not prove lack of useful task information. Norm/mass correlations are not causal effects.\n'
    text+='\n## CT permutation\n\n'+table(permutation)+'\n\nFive fixed-seed within-validation-fold CT permutations per model; repeated permutations are not independent patients. Performance drops support use of paired CT but do not prove biologically complementary information.\n'
    text+='\n## Interpretation boundaries\n\n- Hierarchical PA versus existing full-UNI PA also changes sampling/aggregation. Hierarchy teacher versus hierarchy PA is the closest new within-suite CT addition comparison. Morphology labels are per-WSI clusters, not validated tissue classes.\n- The eight morphology queries are learned through final Cox; no additional tissue/DFS patch labels exist.\n- Unbalanced OT relaxes marginal penalties (rho1,epsilon0.1) then row-normalizes for feature aggregation. It is a distinct hypothesis, not a claim to reproduce OT-CGN. Uniform balanced OT followed by mean query pooling can collapse to the mean V; the existing baseline uses learned pooling, not a mandatory uniform mean.\n- Larger KD lists use additional differentiable training-patient forwards while Cox uses the original32 groups. Extra computation, additional patient exposure and changed KD event weighting remain real changes.\n- Gradient matching is at risk-output level to raw MSE with a safety cap100; it does not match all network parameter gradients. Centered MSE removes a batch mean and does not normalize scale. Teacher targets are same-fold in-sample teacher predictions, not OOF.\n- No new feature-alignment loss was introduced: output distillation does not require hidden feature dimensions or spaces to match.\n'
    (result/'report.md').write_text(text)
    (result/'verification.json').write_text(json.dumps(dict(new_models=7,verified_folds=verified,unique_val_patients_each=721,cindex_and_auc_recomputed=True),indent=2))
    # Refuse to mix any user's staged files into this auto-publication.
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():raise RuntimeError('Unrelated staged files; automatic push withheld')
    files=[]
    for experiment in ['33_cluster_conditioned_teacher','34_radiomics_ot_v8','35_pathology_early_steps','36_integrated_mechanism_analysis']:
        base=ROOT/'tests'/experiment
        for p in base.rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts or 'checkpoints' in p.parts:continue
            if p.stat().st_size>1024*1024:continue
            if p.suffix not in {'.py','.md','.csv','.json','.yaml','.log','.png'}:continue
            if any(token in p.name for token in ['prediction','patient_orders','patient_query','risk_sets']):continue
            # Avoid intermediate snapshot folders and interrupted old CPU results.
            if any(part.startswith('step_') or part.startswith('fold_') for part in p.relative_to(base).parts):continue
            if experiment=='33_cluster_conditioned_teacher' and 'results' in p.parts and p.parent.name.endswith('seed123'):continue
            files.append(str(p.relative_to(ROOT)))
    subprocess.run(['git','add','-f','--',*sorted(set(files))],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    subprocess.run(['git','commit','-m','Add integrated early-learning, morphology-query and distillation diagnostics'],cwd=ROOT,check=True)
    subprocess.run(['git','push','origin','main'],cwd=ROOT,check=True,timeout=180)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (HERE/'publication.json').write_text(json.dumps(dict(commit=commit,pushed=True,files=len(files)),indent=2))
    print('Verified and pushed '+commit,flush=True)


if __name__=='__main__':main()
