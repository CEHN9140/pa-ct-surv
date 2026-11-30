"""Three fixed controlled studies; no main-flow modification."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
from functools import partial
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from models import ee_rank,AdaptiveTeacher
from loss import cox_loss,risk_set_listwise_kd as kd_original
TEACHER=ROOT/'results/pact_v8/pact_radiomics/eagle_top25_radiomics_crossattention_class_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4_pamtalignk2_w10'
ARMS=['pa_ee0','pa_ee0.1','pa_ee1','teacher_equal','teacher_adaptive','kd_t0.5','kd_t1','kd_t2','kd_t4','kd_t8']


def norm(grads):return float(torch.stack([g.detach().square().sum() for g in grads if g is not None]).sum().sqrt())


def instrumented_train(model,train_loader,val_loader,optimizer,args,device,fold,checkpoint_dir,teacher_risks=None):
    import ct_train
    history=[];params=tuple(model.parameters())
    def loss(student,teacher,time,event,temperature=1.):
        kd=kd_original(student,teacher,time,event,temperature)
        cox=cox_loss(student,time,event)
        kg=torch.autograd.grad(kd,params,retain_graph=True,allow_unused=True)
        cg=torch.autograd.grad(cox,params,retain_graph=True,allow_unused=True)
        kr,=torch.autograd.grad(kd,student,retain_graph=True)
        cr,=torch.autograd.grad(cox,student,retain_graph=True)
        entropy=[];count=[]
        for i in torch.where(event>0)[0]:
            p=(teacher[time>=time[i]]/temperature).softmax(0)
            count.append(len(p))
            if len(p)>1:entropy.append(float((-(p*p.clamp_min(1e-12).log()).sum()/np.log(len(p))).detach()))
        history.append(dict(fold=fold,update=len(history)+1,temperature=temperature,
            teacher_entropy=np.mean(entropy) if entropy else np.nan,risk_set_size=np.mean(count) if count else 0,
            cox=float(cox.detach()),kd=float(kd.detach()),kd_parameter_grad=norm(kg),cox_parameter_grad=norm(cg),
            kd_risk_grad=float(kr.detach().norm()),cox_risk_grad=float(cr.detach().norm())))
        return kd
    with patch.object(ct_train,'risk_set_listwise_kd',loss):
        trained=ct_train.train_ct(model,train_loader,val_loader,optimizer,args,device,fold,checkpoint_dir,teacher_risks)
    pd.DataFrame(history).to_csv(Path(checkpoint_dir)/'gradient_entropy_diagnostics.csv',index=False)
    return trained


def pathology(arm,result,checkpoints,args,device):
    from dataset import cv_splits,build_dataloader
    from model.build import Pa_Model
    from path_train import train_path
    from cox_utils import evaluate_survival
    from utils import seed_everything,save_cv_results
    spec=importlib.util.spec_from_file_location('early_diag_data',ROOT/'tests/35_pathology_early_steps/diagnose.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    data=module.Cached();weight=float(arm.removeprefix('pa_ee'));rows=[]
    for fold,(train,val) in enumerate(cv_splits(data.samples)):
        seed_everything(123);tr=build_dataloader(data,train,batch_size=1,shuffle=True,num_workers=0)
        te=build_dataloader(data,train,batch_size=32,num_workers=0);va=build_dataloader(data,val,batch_size=32,num_workers=0)
        model=Pa_Model('abmil',feature_dim=1280,abmil_dropout=.25,l2_normalize=False).to(device)
        history=[]
        def criterion(r,t,e):
            c=cox_loss(r,t,e);ee=ee_rank(r,t,e)
            history.append(dict(phase='train' if torch.is_grad_enabled() else 'val',call=len(history)+1,cox=float(c.detach()),ee=float(ee.detach()),ee_weight=weight))
            return c+weight*ee
        ck=checkpoints/f'fold_{fold}';ck.mkdir();dest=result/f'fold_{fold}';dest.mkdir()
        model=train_path(model,tr,va,torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4),args,device,fold,ck,criterion=criterion)
        m=evaluate_survival(model,te,va,device,save_dir=dest)
        pd.DataFrame(history).to_csv(dest/'loss_components.csv',index=False);rows.append(dict(fold=fold,**m))
    save_cv_results(rows,result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS,required=True);arm=parser.parse_args().arm
    import ct_radiomics_train as training
    from dataset import load_radiomics_cohort,load_radiomics_features
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    result=HERE/'results'/arm;ck=HERE/'checkpoints'/arm;log=HERE/'logs'/f'{arm}.log'
    training.check_output_dirs(result,ck);log.parent.mkdir(exist_ok=True)
    with log.open('x',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        torch.set_num_threads(1);device=torch.device('cuda:0')
        args=SimpleNamespace(num_epochs=30,patience=10,lr=1e-4,weight_decay=5e-4,batch_size=32,cox_batch_size=32,dropout=.25,seed=123,survival_loss='cox')
        config=dict(vars(args),arm=arm,initialization='new downstream modules, fixed public patch features; no trained unimodal initialization',protocol='v8 saved five folds, validation C-index selects epoch, exploratory',source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
        if arm.startswith('pa_'):
            result.mkdir(parents=True);ck.mkdir(parents=True)
            (result/'run_config.json').write_text(json.dumps(config,indent=2))
            pathology(arm,result,ck,args,device)
        else:
            cohort=load_radiomics_cohort(ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv')
            feature=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv');features=load_radiomics_features(feature,cohort)
            config.update(cohort_sha256=hashlib.sha256((ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv').read_bytes()).hexdigest(),feature_sha256=hashlib.sha256(feature.read_bytes()).hexdigest())
            if arm.startswith('teacher_'):
                args.fusion_type='crossattention';args.radiomics_grouping='class';args.pa_l2_normalize=False;args.pa_model='abmil';args.alignment_weight=args.lambda_ct=args.lambda_pa=0.
                config.update(fusion='patient-gated branch risks' if arm.endswith('adaptive') else 'joint equal branch risks',loss='fused Cox only',initial_gate=.5)
                with patch.object(training,'RadiomicsTeacher',partial(AdaptiveTeacher,adaptive=arm.endswith('adaptive'))):
                    training.fit_folds(cohort,features,result,ck,args,device,config)
            else:
                args.teacher_results=str(TEACHER);args.distill_mode='listwise_kd';args.alpha_kd=10.;args.kd_temperature=float(arm.removeprefix('kd_t'));args.kd_only=False
                config.update(teacher=str(TEACHER),temperature=args.kd_temperature,distillation_weight=10.,loss='Cox + 10*T^2*KL, unchanged risk-set KD')
                with patch.object(training,'train_ct',instrumented_train):training.fit_folds(cohort,features,result,ck,args,device,config)
        (result/'completed.json').write_text(json.dumps(dict(folds=5,arm=arm,patients=721)))


if __name__=='__main__':main()
