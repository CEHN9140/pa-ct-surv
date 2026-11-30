"""Explicitly authorized diagnostic-only unimodal initialization; no outer-val pretraining selection."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sksurv.metrics import concordance_index_censored
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from run import COHORT,FEATURE,JointTeacher,calibrated_predict,train_joint
from dataset import load_radiomics_cohort,load_radiomics_features,radiomics_feature_groups,RadiomicsPaDataset,build_dataloader
from model.build import Pa_Model
from model.radiomics import DeepSurv
from cox_utils import evaluate_survival
from loss import cox_loss
from utils import seed_everything


def predict_branch(model,data,indices,branch,device):
    model.eval();risks=[]
    with torch.no_grad():
        for ct,pa,_,_,_ in build_dataloader(data,indices,batch_size=32,num_workers=0):
            output=model(pa.to(device)) if branch=='pa' else model(ct.to(device))
            risks.extend((output[0] if isinstance(output,tuple) else output).cpu().tolist())
    return np.asarray(risks)


def pretrain(branch,data,train,device,epochs,stop=None):
    seed_everything(123)
    model=(Pa_Model('abmil',feature_dim=1280,abmil_dropout=.25,l2_normalize=False) if branch=='pa' else DeepSurv(data.features.shape[1],dropout=.25)).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
    loader=build_dataloader(data,train,batch_size=32,shuffle=True,merge_tail=True,num_workers=0)
    best=-np.inf;selected=0;wait=0
    for epoch in range(1,epochs+1):
        model.train()
        for ct,pa,e,t,_ in loader:
            output=model(pa.to(device)) if branch=='pa' else model(ct.to(device))
            risk=output[0] if isinstance(output,tuple) else output
            loss=cox_loss(risk,t.to(device),e.to(device));optimizer.zero_grad();loss.backward();optimizer.step()
        if stop is not None:
            risk=predict_branch(model,data,stop,branch,device);part=data.samples.iloc[stop]
            c=concordance_index_censored(part.event.to_numpy(bool),part.time,risk)[0]
            print(f'{branch} pretrain Epoch{epoch} STOP C={c:.4f}',flush=True)
            if c>best:best=c;selected=epoch;wait=0
            else:wait+=1
            if wait>=10:break
    return model,selected if stop is not None else epochs


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--fold',type=int,choices=range(5),required=True);fold=parser.parse_args().fold
    log=HERE/'logs'/f'warm_fold_{fold}.log';log.parent.mkdir(exist_ok=True)
    with log.open('x',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        torch.set_num_threads(1)
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        device=torch.device('cuda:0');cohort=load_radiomics_cohort(COHORT);features=load_radiomics_features(FEATURE,cohort)
        train=np.flatnonzero(cohort.split.to_numpy()!=fold);val=np.flatnonzero(cohort.split.to_numpy()==fold)
        fit,stop=train_test_split(train,test_size=.2,random_state=123,stratify=cohort.iloc[train].event)
        fit_data=RadiomicsPaDataset(cohort,features,fit);full_data=RadiomicsPaDataset(cohort,features,train)
        states={};budgets={}
        for branch in ['pa','ct']:
            model,epoch=pretrain(branch,fit_data,fit,device,30,stop);del model
            model,_=pretrain(branch,full_data,train,device,epoch)
            states[branch]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};budgets[branch]=epoch;del model
        args=SimpleNamespace(num_epochs=30,patience=10)
        for arm in ['joint_warm_initial','joint_warm_c','joint_warm_d']:
            result=HERE/'results'/arm;result.mkdir(parents=True,exist_ok=True);dest=result/f'fold_{fold}';dest.mkdir()
            checkpoint=HERE/'checkpoints'/arm/f'fold_{fold}';checkpoint.mkdir(parents=True)
            seed_everything(123)
            model=JointTeacher(features.shape[1],radiomics_feature_groups(features.columns.tolist(),'class'),residual=False).to(device)
            model.pa_branch.load_state_dict(states['pa'],strict=True);model.ct_branch.load_state_dict(states['ct'],strict=True)
            calibrated_predict(model,full_data,train,device,True,train)
            if arm!='joint_warm_initial':model=train_joint(model,full_data,train,val,args,device,checkpoint,.3 if arm=='joint_warm_d' else 0.)
            else:torch.save(model.state_dict(),checkpoint/'best_model.pth')
            tr=build_dataloader(full_data,train,batch_size=32,num_workers=0);va=build_dataloader(full_data,val,batch_size=32,num_workers=0)
            m=evaluate_survival(model,tr,va,device,save_dir=dest)
            for split,idx in [('train',train),('val',val)]:
                out=calibrated_predict(model,full_data,idx,device);part=cohort.iloc[idx]
                for branch,column in [('ct',1),('pa',2)]:
                    pd.DataFrame({'case_id':part.case_id,'dfs.status':part.event,'dfs.month':part.time,'risk_score':out[:,column].numpy()}).to_csv(dest/f'{branch}_{split}_predictions.csv',index=False)
            (dest/'metrics.json').write_text(json.dumps(dict(fold=fold,**m)))
            (dest/'pretrain_protocol.json').write_text(json.dumps(dict(diagnostic_only=True,explicit_user_authorization=True,budgets=budgets,fit_n=len(fit),stop_n=len(stop),outer_train_n=len(train),outer_val_used_for_unimodal_selection=False),indent=2))
        (HERE/'results'/f'warm_fold_{fold}_completed.json').write_text(json.dumps(dict(fold=fold,completed=True,diagnostic_only=True)))


if __name__=='__main__':main()
