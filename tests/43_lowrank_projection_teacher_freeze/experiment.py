"""Low-rank projection continuation and matched joint-teacher module freezing."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tests/42_patch_projection_learning_rate'))
from run import (COHORT,FEATURE,Pa_Model,RadiomicsTeacher,RadiomicsPaDataset,
                 load_radiomics_cohort,load_radiomics_features,load_path_feature,
                 radiomics_feature_groups,cv_splits,seed_everything,train_epoch,predict,metrics)

RANK=16
FREEZES={'freeze_ct':['ct_encoders'],'freeze_query':['pa_projection'],
         'freeze_cross':['coattn'],'freeze_fusion':['fusion'],
         'freeze_inputs':['pa_branch.compression','ct_encoders']}


class LowRankLinear(nn.Module):
    def __init__(self,base,rank=RANK):
        super().__init__()
        if rank<=0 or rank>min(base.in_features,base.out_features):raise ValueError('Invalid rank')
        self.in_features,self.out_features=base.in_features,base.out_features
        self.register_buffer('weight',base.weight.detach().clone())
        self.register_buffer('bias',None if base.bias is None else base.bias.detach().clone())
        self.A=nn.Parameter(base.weight.new_empty(rank,base.in_features));nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.B=nn.Parameter(base.weight.new_zeros(base.out_features,rank))
    def forward(self,x):return F.linear(x,self.weight,self.bias)+F.linear(F.linear(x,self.A),self.B)


def restore_optimizer(model,saved):
    for p in model.parameters():p.requires_grad_(True)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
    optimizer.load_state_dict(deepcopy(saved));return optimizer


def install_lowrank(model,optimizer,rank=RANK):
    original=model.mil.compression[0];old=list(original.parameters());ids={id(p) for p in old}
    adapter=LowRankLinear(original,rank);model.mil.compression[0]=adapter
    for group in optimizer.param_groups:group['params']=[p for p in group['params'] if id(p) not in ids]
    for p in old:optimizer.state.pop(p,None)
    options={k:v for k,v in optimizer.param_groups[0].items() if k!='params'}
    optimizer.add_param_group(dict(options,params=list(adapter.parameters())))
    return adapter


def freeze_modules(model,names):
    for name in names:
        for p in model.get_submodule(name).parameters():p.requires_grad_(False)


def select_state(model,names):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if any(k.startswith(n+'.') for n in names)}


def source(study,fold):
    if study=='pathology':return ROOT/f'tests/41_recovery_controls_module_freeze/private/freeze/fold_{fold}'
    return ROOT/f'tests/42_patch_projection_learning_rate/private/teacher/fold_{fold}'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',choices=['pathology','teacher'],required=True);study=parser.parse_args().study
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);device=torch.device('cuda:0');print(study,torch.cuda.get_device_name(0),flush=True)
    out=HERE/'results'/study;private=HERE/'private'/study;out.mkdir(parents=True,exist_ok=True);private.mkdir(parents=True,exist_ok=True)
    cohort=load_radiomics_cohort(COHORT);features=load_radiomics_features(FEATURE,cohort) if study=='teacher' else None
    bags=[load_path_feature(p,1280) for p in cohort.pa_path] if study=='pathology' else None
    class Data(Dataset):
        def __len__(self):return len(cohort)
        def __getitem__(self,i):
            p=cohort.iloc[i];return bags[i],torch.tensor(p.event,dtype=torch.float32),torch.tensor(p.time,dtype=torch.float32),p.pa_id
    rows=[];audits=[];components=[]
    old_audits=json.loads((ROOT/('tests/41_recovery_controls_module_freeze/results/freeze/audit.json' if study=='pathology' else 'tests/42_patch_projection_learning_rate/results/teacher/audit.json')).read_text())
    for fold,(train,val) in enumerate(cv_splits(cohort)):
        seed_everything(123);dest=private/f'fold_{fold}';dest.mkdir(exist_ok=True);old=source(study,fold)
        common=torch.load(old/'epoch5.pth',map_location='cpu',weights_only=True)
        def new_model():
            if study=='pathology':return Pa_Model(model_name='abmil',feature_dim=1280,abmil_dropout=.25,l2_normalize=False).to(device)
            return RadiomicsTeacher(features.shape[1],fusion_type='crossattention',dropout=.25,feature_groups=radiomics_feature_groups(features.columns.tolist(),'class'),alignment_topk=2).to(device)
        data=Data() if study=='pathology' else RadiomicsPaDataset(cohort,features,train)
        expected=next(a['order_hashes'] for a in old_audits if a['fold']==fold and a['arm']=='baseline')
        def record(arm,values):
            np.savez_compressed(dest/f'{arm}_risks.npz',**values)
            for label,r in values.items():
                for split,idx in [('train',train),('val',val)]:rows.append(dict(fold=fold,arm=arm,epoch=int(label[5:]),split=split,**metrics(r[idx],cohort.iloc[idx],cohort.iloc[train])))
        for name,oldname in [('baseline','baseline'),('freeze_patch','freeze_patch' if study=='pathology' else 'freeze')]:
            record(name,dict(np.load(old/f'{oldname}_risks.npz')))
        arms={'lowrank16':[]} if study=='pathology' else FREEZES
        r5=np.load(dest/'baseline_risks.npz')['epoch5']
        for arm,names in arms.items():
            model=new_model();model.load_state_dict(common['model']);optimizer=restore_optimizer(model,common['optimizer'])
            if study=='pathology':
                adapter=install_lowrank(model,optimizer);initial={k:v.detach().cpu().clone() for k,v in adapter.named_buffers()}
                assert sum(p.numel() for p in adapter.parameters())==28672
            else:
                freeze_modules(model,names);initial=select_state(model,names)
            matched=predict(model,data,study,device);np.testing.assert_allclose(matched,r5,rtol=1e-4,atol=2e-5)
            torch.set_rng_state(common['cpu_rng'].cpu());torch.cuda.set_rng_state(common['cuda_rng'].cpu(),device)
            values={'epoch5':r5};orders=[]
            for epoch in range(6,31):
                order,loss=train_epoch(model,data,train,optimizer,study,device);orders.append(order)
                components.append(dict(fold=fold,arm=arm,epoch=epoch,cox_loss=loss[0],pamt_loss=loss[1],weighted_pamt=10*loss[1],total_loss=loss[2]))
                if epoch not in [10,20,30]:continue
                values[f'epoch{epoch}']=predict(model,data,study,device)
                print(f'{study} fold{fold} {arm} epoch{epoch} | Cox={loss[0]:.4f} PAMT={loss[1]:.4f}',flush=True)
            assert orders==expected,'Patient order mismatch'
            after={k:v.detach().cpu() for k,v in adapter.named_buffers()} if study=='pathology' else select_state(model,names)
            assert all(torch.equal(v,after[k]) for k,v in initial.items()),'Frozen state changed'
            torch.save(model.state_dict(),dest/f'{arm}_epoch30.pth');record(arm,values)
            audits.append(dict(fold=fold,arm=arm,source_epoch5=str((old/'epoch5.pth').relative_to(ROOT)),initial_function_matches=True,frozen_tensors_unchanged=True,patient_orders_match=True,unaffected_adam_states_preserved=True,new_factor_moments='fresh' if study=='pathology' else None,order_hashes=orders))
        pd.DataFrame(rows).to_csv(out/'trajectory.csv',index=False);pd.DataFrame(components).to_csv(out/'components.csv',index=False)
        (out/'audit.json').write_text(json.dumps(audits,indent=2))
    frame=pd.DataFrame(rows);frame.groupby(['arm','epoch','split'],as_index=False).mean(numeric_only=True).drop(columns='fold').to_csv(out/'summary.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(study=study,folds=5,patients=721,events=251,seed=123,fork_epoch=5,total_epochs=30,lr=1e-4,weight_decay=5e-4,dropout=.25,cox_batch_size=32,pamt_weight=10 if study=='teacher' else 0,rank=RANK if study=='pathology' else None,lowrank_scaling=1,teacher_freezes=FREEZES if study=='teacher' else None,selection='fixed epoch30, no validation rank/module/checkpoint selection',initialization='teacher own joint epoch5 state, originally new downstream modules; no trained unimodal initialization' if study=='teacher' else 'unimodal diagnostic continuation from test41'),indent=2))
    (out/'completed.json').write_text(json.dumps(dict(folds=5,arms=7 if study=='teacher' else 3,new_continuations=25 if study=='teacher' else 5)))


if __name__=='__main__':main()
