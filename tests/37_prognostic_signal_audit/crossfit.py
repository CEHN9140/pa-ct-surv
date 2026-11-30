"""One outer fold: matched in-sample/strict-OOF teacher targets and four students."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from common import HERE,COHORT,FEATURE,PaData,predict,train_teacher,calibrate
from dataset import load_radiomics_cohort,load_radiomics_features,radiomics_feature_groups,RadiomicsDataset,build_dataloader
from model.radiomics import RadiomicsTeacher,DeepSurv
from ct_train import train_ct
from cox_utils import evaluate_survival
from utils import seed_everything


def inner_splits(cohort,outer_train):
    outer_train=np.asarray(outer_train)
    for k,(tr,held) in enumerate(StratifiedKFold(3,shuffle=True,random_state=123).split(outer_train,cohort.iloc[outer_train].event)):
        complement=outer_train[tr];held=outer_train[held]
        fit,stop=train_test_split(complement,test_size=.2,random_state=123,stratify=cohort.iloc[complement].event)
        assert not (set(held)&(set(fit)|set(stop))) and set(fit)|set(stop)==set(complement)
        yield k,complement,held,np.asarray(fit),np.asarray(stop)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fold',type=int,choices=range(5),required=True);fold=parser.parse_args().fold
    result=HERE/'results'/f'crossfit_fold_{fold}';checkpoint=HERE/'checkpoints'/f'crossfit_fold_{fold}'
    log=HERE/'logs'/f'crossfit_fold_{fold}.log';log.parent.mkdir(exist_ok=True)
    if result.exists() or log.exists():raise FileExistsError('Existing crossfit outputs')
    result.mkdir(parents=True);checkpoint.mkdir(parents=True)
    with log.open('x',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        torch.set_num_threads(1)
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        device=torch.device('cuda:0');cohort=load_radiomics_cohort(COHORT);features=load_radiomics_features(FEATURE,cohort)
        bags=[__import__('dataset').load_path_feature(p,1280) for p in cohort.pa_path]
        train=np.flatnonzero(cohort.split.to_numpy()!=fold);val=np.flatnonzero(cohort.split.to_numpy()==fold)
        config=dict(input_dim=features.shape[1],fusion_type='crossattention',dropout=.25,pa_l2_normalize=False,pa_model='abmil',alignment_topk=2,feature_groups=radiomics_feature_groups(features.columns.tolist(),'class'))
        (result/'run_config.json').write_text(json.dumps(dict(fold=fold,cohort_sha256=hashlib.sha256(COHORT.read_bytes()).hexdigest(),teacher=config,teacher_alignment_weight=10,student_lr=1e-4,student_weight=10,student_temperature=8,protocol='innerFIT/STOP epoch selection, refit complement, HELD labels never used to train/select teacher'),indent=2))
        parts=list(inner_splits(cohort,train));owner={int(i):k for k,_,held,_,_ in parts for i in held}
        oof={};insample={};calibrations=[];outer_predictions=[];proof=[]
        for k,complement,held,fit,stop in parts:
            seed_everything(123)
            data=PaData(cohort,features,fit,bags);model=RadiomicsTeacher(**config).to(device)
            print(f'Outer{fold} inner{k}: FIT{len(fit)} STOP{len(stop)} HELD{len(held)}',flush=True)
            selected=train_teacher(model,data,fit,device,30,stop)
            del model
            seed_everything(123)
            data=PaData(cohort,features,complement,bags);model=RadiomicsTeacher(**config).to(device)
            train_teacher(model,data,complement,device,selected)
            refit_risk=predict(model,data,complement,device)
            held_risk,mean,sd=calibrate(predict(model,data,held,device),refit_risk)
            for i,r in zip(held,held_risk):oof[str(cohort.iloc[i].case_id)]=float(r)
            normalized=(refit_risk-mean)/sd
            for i,r in zip(complement,normalized):
                # Patient in HELD bucket h uses in-sample teacher (h+1)%3.
                if k==(owner[int(i)]+1)%3:insample[str(cohort.iloc[i].case_id)]=float(r)
            outer_predictions.append((predict(model,data,val,device)-mean)/sd)
            calibrations.append(dict(inner=k,epoch=selected,mean=mean,sd=sd,fit_n=len(fit),stop_n=len(stop),held_n=len(held),refit_n=len(complement)))
            proof.append(dict(inner=k,fit=fit.tolist(),stop=stop.tolist(),held=held.tolist(),refit=complement.tolist()))
            torch.save(model.state_dict(),checkpoint/f'teacher_inner{k}.pth');del model
        expected=set(cohort.iloc[train].case_id)
        assert set(oof)==set(insample)==expected
        pd.DataFrame(calibrations).to_csv(result/'teacher_calibration.csv',index=False)
        (result/'patient_splits.json').write_text(json.dumps(proof))
        part=cohort.iloc[train]
        pd.DataFrame(dict(case_id=part.case_id,event=part.event,time=part.time,oof=[oof[i] for i in part.case_id],insample=[insample[i] for i in part.case_id])).to_csv(result/'teacher_patient_targets.csv',index=False)
        va=cohort.iloc[val]
        pd.DataFrame({'case_id':va.case_id,'dfs.status':va.event,'dfs.month':va.time,'risk_score':np.mean(outer_predictions,axis=0)}).to_csv(result/'teacher_val_predictions.csv',index=False)
        rows=[]
        for source,targets in [('insample',insample),('oof',oof)]:
            for mode in ['mse','listwise_kd']:
                name=f'{source}_{mode}';dest=result/name;dest.mkdir();ck=checkpoint/name;ck.mkdir()
                seed_everything(123);data=RadiomicsDataset(cohort,features,train)
                train_loader=build_dataloader(data,train,batch_size=32,shuffle=True,merge_tail=True,num_workers=0)
                train_eval=build_dataloader(data,train,batch_size=32,num_workers=0);val_loader=build_dataloader(data,val,batch_size=32,num_workers=0)
                model=DeepSurv(features.shape[1],dropout=.25).to(device)
                args=SimpleNamespace(num_epochs=30,patience=10,alpha_kd=10.,distill_mode=mode,kd_temperature=8.,survival_loss='cox')
                model=train_ct(model,train_loader,val_loader,torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4),args,device,fold,ck,targets)
                metrics=evaluate_survival(model,train_eval,val_loader,device,save_dir=dest)
                rows.append(dict(fold=fold,source=source,mode=mode,**metrics));del model
        pd.DataFrame(rows).to_csv(result/'student_metrics.csv',index=False)
        (result/'completed.json').write_text(json.dumps(dict(fold=fold,teachers=6,students=4,patients=len(cohort))))


if __name__=='__main__':main()
