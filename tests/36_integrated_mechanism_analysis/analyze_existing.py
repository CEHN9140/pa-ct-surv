"""Read-only early-learning, query-space and teacher perturbation diagnostics."""
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import yaml
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from models import readers
from model.radiomics import RadiomicsTeacher
from dataset import load_radiomics_cohort,load_radiomics_features,load_path_feature
from sksurv.metrics import concordance_index_censored


def offdiag_cos(x):
    x=F.normalize(x.float(),dim=-1);s=x@x.T
    mask=~torch.eye(len(x),device=x.device,dtype=torch.bool)
    return float(s[mask].mean())


def main():
    out=HERE/'results/existing_analysis';out.mkdir(parents=True,exist_ok=True)
    early=ROOT/'tests/35_pathology_early_steps/results/trajectory.csv'
    if not (early.parent/'completed.json').exists():raise RuntimeError('Epoch0 diagnostics must be complete')
    df=pd.read_csv(early);df.groupby(['epoch','step','split'],as_index=False).mean(numeric_only=True).to_csv(out/'early_trajectory_mean.csv',index=False)
    rows=[]
    for (fold,split),part in df.groupby(['fold','split']):
        part=part.sort_values('step');first=part[part.epoch==1].iloc[-1];initial=part.iloc[0];late=part.iloc[-1]
        rows.append(dict(fold=fold,split=split,initial_c=initial.cindex,step1_c=part.iloc[1].cindex,epoch1_c=first.cindex,last_c=late.cindex,
            initial_ee=initial.EE_cindex,epoch1_ee=first.EE_cindex,last_ee=late.EE_cindex,initial_loss=initial.cox_loss,epoch1_loss=first.cox_loss,last_loss=late.cox_loss))
    pd.DataFrame(rows).to_csv(out/'early_summary.csv',index=False)
    torch.set_num_threads(1);device=torch.device('cuda:0')
    cohort=load_radiomics_cohort(ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv')
    features=load_radiomics_features('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv',cohort)
    bags=[load_path_feature(p,1280) for p in cohort.pa_path]
    tag='eagle_top25_radiomics_crossattention_class_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4'
    references={'dot':ROOT/'checkpoints/pact_v8/pact_radiomics'/tag,'pamt10':ROOT/'checkpoints/pact_v8/pact_radiomics'/f'{tag}_pamtalignk2_w10',
        **{mode:ROOT/'tests/34_radiomics_ot_v8/checkpoints'/f'eagle_top25_radiomics_cosine_{mode}_eps0.1_cox_v8_seed123' for mode in ['softmax','ot']}}
    records=[];permutations=[]
    for name,base in references.items():
        for fold in range(5):
            folder=base/f'fold_{fold}'
            config=yaml.safe_load((folder/'model_config.yaml').read_text())
            model=(readers.OTTeacher(**config,reader_mode=name) if name in ['ot','softmax'] else RadiomicsTeacher(**config)).to(device).eval()
            model.load_state_dict(torch.load(folder/'best_model.pth',map_location=device,weights_only=True),strict=True)
            values=torch.tensor(joblib.load(folder/'preprocessor.joblib').transform(features),dtype=torch.float32,device=device)
            indices=np.flatnonzero(cohort.split.to_numpy()==fold)
            capture={}
            def hook(module,args):capture['q'],capture['k']=args[0].detach(),args[1].detach()
            handle=model.coattn.register_forward_pre_hook(hook)
            risk=[];shift_risks=[[] for _ in range(5)]
            permutations_idx=[np.random.default_rng(123+j).permutation(indices) for j in range(5)]
            with torch.no_grad():
                for position,index in enumerate(indices):
                    pa=bags[index].unsqueeze(0).to(device)
                    output=model(values[index:index+1],pa,return_attention=True);risk.append(float(output[0]))
                    q0,k0=capture['q'],capture['k'];wq,wk,_=model.coattn.in_proj_weight.chunk(3);bq,bk,_=model.coattn.in_proj_bias.chunk(3)
                    q=F.linear(q0,wq,bq)[0];k=F.linear(k0,wk,bk)[0];attn=output[-1][0]
                    kn=k.norm(dim=-1).cpu().numpy();mass=attn.mean(0).cpu().numpy()
                    corr=float(pd.Series(kn).corr(pd.Series(mass),method='spearman')) if np.std(kn)>0 and np.std(mass)>0 else float('nan')
                    records.append(dict(model=name,fold=fold,case_id=str(cohort.iloc[index].pa_id),raw_pa_cos=offdiag_cos(pa[0]),
                        external_query_cos=offdiag_cos(q0[0]),internal_query_cos=offdiag_cos(q),attention_row_cos=offdiag_cos(attn),
                        q_norm=float(q.norm(dim=-1).mean()),k_norm=float(k.norm(dim=-1).mean()),key_norm_column_mass_spearman=corr,
                        dot_logit_sd=float((q@k.T/(256**.5)).std()),attention_normalized_entropy=float((-(attn*attn.clamp_min(1e-12).log()).sum(-1)/np.log(7)).mean())))
                    for j,perm in enumerate(permutations_idx):shift_risks[j].append(float(model(values[perm[position]:perm[position]+1],pa)[0]))
            handle.remove()
            event=cohort.iloc[indices].event.to_numpy(bool);time=cohort.iloc[indices].time.to_numpy()
            full=concordance_index_censored(event,time,np.array(risk))[0]
            for j,r in enumerate(shift_risks):
                c=concordance_index_censored(event,time,np.array(r))[0]
                permutations.append(dict(model=name,fold=fold,repeat=j,paired_cindex=full,permuted_cindex=c,delta=c-full,
                    risk_rmse=float(np.sqrt(np.mean((np.array(r)-risk)**2)))))
            print(f'Query diagnostics {name} fold{fold} done',flush=True)
    frame=pd.DataFrame(records);frame.to_csv(out/'patient_query_diagnostics.csv',index=False)
    frame.drop(columns=['case_id']).groupby(['model','fold'],as_index=False).mean().to_csv(out/'query_fold_summary.csv',index=False)
    pd.DataFrame(permutations).to_csv(out/'ct_permutation_summary.csv',index=False)
    (out/'completed.json').write_text(json.dumps(dict(models=4,folds=5,patients_per_model=721,permutation_repeats=5)))


if __name__=='__main__':main()
