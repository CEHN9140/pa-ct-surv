"""Projection-only LR changes after a shared five-epoch optimization trajectory."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tests/40_transfer_alignment_stability'))
from analysis import (COHORT,FEATURE,load_radiomics_cohort,load_radiomics_features,load_path_feature,
                      cv_splits,build_dataloader,cox_batch_sizes,Pa_Model,RadiomicsTeacher,
                      RadiomicsPaDataset,cox_loss,seed_everything,metrics)
from dataset import radiomics_feature_groups

RATES={'baseline':1e-4,'lr5e-5':5e-5,'lr1e-5':1e-5,'lr1e-6':1e-6,'freeze':0.}


def projection(model,study):return model.mil.compression if study=='pathology' else model.pa_branch.compression


def branch_optimizer(model,layer,saved,lr):
    """Restore moments first; then split groups without losing parameter states."""
    for p in model.parameters():p.requires_grad_(True)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
    optimizer.load_state_dict(deepcopy(saved))
    if lr==1e-4:return optimizer
    params=list(layer.parameters());ids={id(p) for p in params}
    original=optimizer.param_groups[0]
    original['params']=[p for p in original['params'] if id(p) not in ids]
    settings={k:v for k,v in original.items() if k!='params'}
    optimizer.add_param_group(dict(settings,params=params,lr=lr))
    if lr==0:
        for p in params:p.requires_grad_(False)
    return optimizer


def train_epoch(model,data,train,optimizer,study,device):
    loader=build_dataloader(data,train,batch_size=1,shuffle=True,num_workers=0)
    ends=set(np.cumsum(cox_batch_sizes(len(train),32)).tolist())
    model.train();optimizer.zero_grad();rr=[];ee=[];tt=[];aa=[];order=[];losses=[]
    for pos,batch in enumerate(loader,1):
        if study=='teacher':
            ct,pa,e,t,ids=batch;output=model(ct.to(device),pa.to(device));r=output[0];aa.append(output[-1])
        else:
            pa,e,t,ids=batch;r=model(pa.to(device))[0]
        order.extend(ids);rr.append(r);ee.append(e.to(device));tt.append(t.to(device))
        if pos not in ends:continue
        cox=cox_loss(torch.cat(rr),torch.cat(tt),torch.cat(ee));align=torch.stack(aa).mean() if aa else cox.new_zeros(())
        total=cox+10*align;assert torch.isfinite(total)
        total.backward();optimizer.step();optimizer.zero_grad()
        losses.append([float(cox.detach()),float(align.detach()),float(total.detach())]);rr=[];ee=[];tt=[];aa=[]
    return hashlib.sha256('\n'.join(order).encode()).hexdigest(),np.mean(losses,axis=0)


def predict(model,data,study,device):
    with torch.random.fork_rng(devices=[0]),torch.no_grad():
        model.eval();values=[]
        for batch in build_dataloader(data,np.arange(len(data)),batch_size=32,num_workers=0):
            if study=='teacher':ct,pa,*_=batch;out=model(ct.to(device),pa.to(device))[0]
            else:pa,*_=batch;out=model(pa.to(device))[0]
            values.append(out.cpu().numpy())
    return np.concatenate(values)


def drift(layer,reference):
    numerator=sum((v.detach().cpu()-reference[k]).square().sum() for k,v in layer.state_dict().items())
    denominator=sum(v.square().sum() for v in reference.values())
    return float((numerator/denominator).sqrt())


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
    rows=[];audit=[];components=[]
    for fold,(train,val) in enumerate(cv_splits(cohort)):
        seed_everything(123);dest=private/f'fold_{fold}';dest.mkdir(exist_ok=True)
        if study=='pathology':
            data=Data();model=Pa_Model(model_name='abmil',feature_dim=1280,abmil_dropout=.25,l2_normalize=False).to(device)
            common=torch.load(ROOT/f'tests/41_recovery_controls_module_freeze/private/freeze/fold_{fold}/epoch5.pth',map_location='cpu',weights_only=True)
            model.load_state_dict(common['model'])
        else:
            data=RadiomicsPaDataset(cohort,features,train)
            model=RadiomicsTeacher(features.shape[1],fusion_type='crossattention',dropout=.25,feature_groups=radiomics_feature_groups(features.columns.tolist(),'class'),alignment_topk=2).to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
            for _ in range(5):train_epoch(model,data,train,optimizer,study,device)
            common=dict(model=deepcopy(model.state_dict()),optimizer=deepcopy(optimizer.state_dict()),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device))
            torch.save(common,dest/'epoch5.pth')
        model.load_state_dict(common['model']);r5=predict(model,data,study,device)
        layer=projection(model,study);reference={k:v.detach().cpu().clone() for k,v in layer.state_dict().items()}
        if study=='pathology':
            old=ROOT/f'tests/41_recovery_controls_module_freeze/private/freeze/fold_{fold}'
            old_audit=json.loads((ROOT/'tests/41_recovery_controls_module_freeze/results/freeze/audit.json').read_text())
            expected_orders=next(r['order_hashes'] for r in old_audit if r['fold']==fold and r['arm']=='baseline')
            for name,oldname in [('baseline','baseline'),('freeze','freeze_patch')]:
                prior=dict(np.load(old/f'{oldname}_risks.npz'));np.testing.assert_allclose(r5,prior['epoch5'],rtol=1e-4,atol=2e-5)
                np.savez_compressed(dest/f'{name}_risks.npz',**prior)
                for label,r in prior.items():
                    for split,idx in [('train',train),('val',val)]:rows.append(dict(fold=fold,arm=name,epoch=int(label[5:]),split=split,projection_drift=0. if name=='freeze' else np.nan,**metrics(r[idx],cohort.iloc[idx],cohort.iloc[train])))
        else:expected_orders=None
        rates=RATES if study=='teacher' else {k:v for k,v in RATES.items() if k not in ['baseline','freeze']}
        for arm,rate in rates.items():
            model.load_state_dict(common['model']);optimizer=branch_optimizer(model,layer,common['optimizer'],rate)
            torch.set_rng_state(common['cpu_rng'].cpu());torch.cuda.set_rng_state(common['cuda_rng'].cpu(),device)
            risks={'epoch5':r5};drifts={5:0.};orders=[]
            for epoch in range(6,31):
                order,loss=train_epoch(model,data,train,optimizer,study,device);orders.append(order)
                components.append(dict(fold=fold,arm=arm,epoch=epoch,cox_loss=loss[0],pamt_loss=loss[1],weighted_pamt=10*loss[1],total_loss=loss[2]))
                if epoch not in [10,20,30]:continue
                risks[f'epoch{epoch}']=predict(model,data,study,device);drifts[epoch]=drift(layer,reference)
                print(f'{study} fold{fold} {arm} epoch{epoch} | Cox={loss[0]:.4f} PAMT={loss[1]:.4f} drift={drifts[epoch]:.4f}',flush=True)
            if expected_orders is None:expected_orders=orders
            assert orders==expected_orders,'Patient orders differ'
            if rate==0:assert drifts[30]==0.,'Frozen projection changed'
            np.savez_compressed(dest/f'{arm}_risks.npz',**risks);torch.save(model.state_dict(),dest/f'{arm}_epoch30.pth')
            for label,r in risks.items():
                epoch=int(label[5:])
                for split,idx in [('train',train),('val',val)]:rows.append(dict(fold=fold,arm=arm,epoch=epoch,split=split,projection_drift=drifts[epoch],**metrics(r[idx],cohort.iloc[idx],cohort.iloc[train])))
            audit.append(dict(fold=fold,arm=arm,compression_lr=rate,other_lr=1e-4,adam_moments_preserved=True,patient_orders_match=True,order_hashes=orders))
        pd.DataFrame(rows).to_csv(out/'trajectory.csv',index=False);pd.DataFrame(components).to_csv(out/'components.csv',index=False)
        (out/'audit.json').write_text(json.dumps(audit,indent=2))
    frame=pd.DataFrame(rows);frame.groupby(['arm','epoch','split'],as_index=False).mean(numeric_only=True).drop(columns='fold').to_csv(out/'summary.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(study=study,folds=5,seed=123,rates=RATES,patients=721,events=251,fork_epoch=5,total_epochs=30,other_lr=1e-4,weight_decay=5e-4,dropout=.25,cox_batch_size=32,pamt_weight=10 if study=='teacher' else 0,initialization='new joint teacher weights' if study=='teacher' else 'test41 common unimodal diagnostic checkpoint',selection='fixed epoch30; no validation rate/epoch selection',adam='common moments preserved; only compression learning rate changed after epoch5'),indent=2))
    (out/'completed.json').write_text(json.dumps(dict(folds=5,arms=5,new_continuations=25 if study=='teacher' else 15)))


if __name__=='__main__':main()
