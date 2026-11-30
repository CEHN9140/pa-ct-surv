"""Independent v8 controlled intervention; shared main-flow fitting protocol."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from models import Hierarchical,UnbalancedTeacher,centered_mse,matched_loss,load
from loss import risk_set_listwise_kd as original_kd
from loss import mse_distill_loss as original_mse
TEACHER=ROOT/'results/pact_v8/pact_radiomics/eagle_top25_radiomics_crossattention_class_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4_pamtalignk2_w10'
ARMS=['hierarchy_pa','hierarchy_teacher','unbalanced_ot','centered_mse','kl128','klfull','kl_matched']


class TrackingLoader:
    def __init__(self,loader,ids):self.loader,self.ids=loader,ids
    def __len__(self):return len(self.loader)
    def __iter__(self):
        for batch in self.loader:
            self.ids[:]=batch[-1];yield batch


def student_trainer(arm,model,train_loader,val_loader,optimizer,args,device,fold,checkpoint_dir,teacher_risks=None):
    import ct_train
    original_train=ct_train.train_ct
    current=[];logs=[];source=train_loader.dataset.dataset
    training_indices=list(train_loader.dataset.indices)
    ids=[str(source.samples.iloc[i].case_id) for i in training_indices]
    lookup=dict(zip(ids,training_indices));rng=np.random.default_rng(123)
    def kd(student,teacher,time,event,temperature=8.):
        risk=student;target=teacher;t=time;e=event
        if arm in {'kl128','klfull'}:
            others=[i for i in ids if i not in set(current)]
            count=len(others) if arm=='klfull' else max(0,128-len(current))
            selected=rng.choice(others,min(count,len(others)),replace=False).tolist()
            if selected:
                idx=[lookup[i] for i in selected]
                with torch.random.fork_rng(devices=[device.index or 0] if device.type=="cuda" else []):extra=model(source.features[idx].to(device))
                risk=torch.cat([student,extra]);target=torch.cat([teacher,student.new_tensor([teacher_risks[i] for i in selected])])
                t=torch.cat([time,student.new_tensor(source.samples.iloc[idx].time.to_numpy())])
                e=torch.cat([event,event.new_tensor(source.samples.iloc[idx].event.to_numpy())])
        loss=original_kd(risk,target,t,e,temperature=8.)
        scale=student.new_tensor(1.)
        if arm=='kl_matched':loss,scale=matched_loss(loss,original_mse(student,teacher),student)
        logs.append(dict(fold=fold,update=len(logs)+1,kd_patients=len(risk),event_anchors=int(e.sum()),scale=float(scale.detach()),weighted_loss=float((10*loss).detach())))
        return loss
    replacements={'mse_distill_loss':centered_mse} if arm=='centered_mse' else {'risk_set_listwise_kd':kd}
    with patch.multiple(ct_train,**replacements):
        trained=original_train(model,TrackingLoader(train_loader,current),val_loader,optimizer,args,device,fold,checkpoint_dir,teacher_risks)
    if logs:pd.DataFrame(logs).to_csv(Path(checkpoint_dir)/'kd_diagnostics.csv',index=False)
    return trained


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS,required=True);arm=parser.parse_args().arm
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    import ct_radiomics_train as training
    from dataset import load_radiomics_cohort,load_radiomics_features
    result=HERE/'results'/arm;checkpoint=HERE/'checkpoints'/arm
    training.check_output_dirs(result,checkpoint)
    log=HERE/'logs'/f'{arm}.log';log.parent.mkdir(exist_ok=True)
    with log.open('x',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        torch.set_num_threads(1)
        hierarchy=arm.startswith('hierarchy');teacher=hierarchy or arm=='unbalanced_ot'
        csv=ROOT/('data/pact_v8/trident_uni/all_label_roi64.csv' if hierarchy else 'data/pact_v8/eagle_top25/all_label_roi64.csv')
        feature=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
        cohort=load_radiomics_cohort(csv);features=load_radiomics_features(feature,cohort)
        args=SimpleNamespace(num_epochs=30,patience=10,lr=1e-4,weight_decay=5e-4,batch_size=32,dropout=.25,seed=123,survival_loss='cox')
        if teacher:
            args.fusion_type='crossattention';args.radiomics_grouping='class';args.pa_l2_normalize=False;args.pa_model='abmil'
            args.cox_batch_size=32;args.lambda_ct=args.lambda_pa=args.alignment_weight=0.
        else:
            args.teacher_results=str(TEACHER);args.alpha_kd=10.;args.kd_temperature=8.;args.kd_only=False
            args.distill_mode='mse' if arm=='centered_mse' else 'listwise_kd'
        config=dict(vars(args),arm=arm,cohort_csv=str(csv),device='cuda:0',n_patients=len(cohort),n_events=int(cohort.event.sum()),
            initialization='new downstream weights, no project unimodal initialization',
            cohort_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
            feature_sha256=hashlib.sha256(feature.read_bytes()).hexdigest(),
            source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},
            protocol='v8 saved5folds, validation C-index chooses epoch, exploratory')
        print(json.dumps(config,indent=2),flush=True)
        from contextlib import ExitStack
        with ExitStack() as stack:
            if hierarchy:
                data=load('integrated_data',ROOT/'tests/33_cluster_conditioned_teacher/data.py')
                stack.enter_context(patch.object(training,'RadiomicsPaDataset',data.GroupDataset))
                stack.enter_context(patch.object(training,'build_dataloader',data.full_eval_loader))
                stack.enter_context(patch.object(training,'RadiomicsTeacher',partial(Hierarchical,pathology_only=arm=='hierarchy_pa')))
            elif teacher:stack.enter_context(patch.object(training,'RadiomicsTeacher',UnbalancedTeacher))
            else:stack.enter_context(patch.object(training,'train_ct',partial(student_trainer,arm)))
            training.fit_folds(cohort,features,result,checkpoint,args,torch.device('cuda:0'),config)
        (result/'completed.json').write_text(json.dumps(dict(folds=5,patients=len(cohort),arm=arm)))


if __name__=='__main__':main()
