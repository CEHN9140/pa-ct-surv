"""Epoch5 single-module freezing; common weights, Adam states and RNG."""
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
from analysis import COHORT,load_radiomics_cohort,load_path_feature,cv_splits,build_dataloader,cox_batch_sizes,Pa_Model,cox_loss,seed_everything,metrics

ARMS=['baseline','freeze_patch','freeze_attention','freeze_post']
MODULES={'freeze_patch':'compression','freeze_attention':'attention','freeze_post':'post_compression'}


def freeze(model,arm):
    for p in model.parameters():p.requires_grad_(True)
    if arm in MODULES:
        for p in getattr(model.mil,MODULES[arm]).parameters():p.requires_grad_(False)


def frozen_state(model,arm):
    return {} if arm=='baseline' else {k:v.detach().cpu().clone() for k,v in getattr(model.mil,MODULES[arm]).state_dict().items()}


def train_epoch(model,loader,optimizer,ends,device):
    model.train();optimizer.zero_grad();rr=[];ee=[];tt=[];ids=[];losses=[]
    for pos,(x,e,t,patient) in enumerate(loader,1):
        ids.extend(patient);rr.append(model(x.to(device))[0]);ee.append(e.to(device));tt.append(t.to(device))
        if pos not in ends:continue
        loss=cox_loss(torch.cat(rr),torch.cat(tt),torch.cat(ee));assert torch.isfinite(loss)
        loss.backward();optimizer.step();optimizer.zero_grad();losses.append(float(loss.detach()));rr=[];ee=[];tt=[]
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest(),float(np.mean(losses))


def predict(model,data,device):
    """Evaluation consumes neither patient sampler nor dropout RNG."""
    with torch.random.fork_rng(devices=[0]),torch.no_grad():
        model.eval();values=[]
        for x,_,_,_ in build_dataloader(data,np.arange(len(data)),batch_size=32,num_workers=0):values.append(model(x.to(device))[0].cpu().numpy())
    return np.concatenate(values)


def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    torch.set_num_threads(1);device=torch.device('cuda:0');print(torch.cuda.get_device_name(0),flush=True)
    out=HERE/'results/freeze';private=HERE/'private/freeze';out.mkdir(parents=True,exist_ok=True);private.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():return
    cohort=load_radiomics_cohort(COHORT);bags=[load_path_feature(p,1280) for p in cohort.pa_path]
    class Data(Dataset):
        def __len__(self):return len(cohort)
        def __getitem__(self,i):
            p=cohort.iloc[i];return bags[i],torch.tensor(p.event,dtype=torch.float32),torch.tensor(p.time,dtype=torch.float32),p.pa_id
    data=Data();rows=[];audit=[]
    for fold,(train,val) in enumerate(cv_splits(cohort)):
        seed_everything(123);model=Pa_Model(model_name='abmil',feature_dim=1280,abmil_dropout=.25,l2_normalize=False).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
        loader=build_dataloader(data,train,batch_size=1,shuffle=True,num_workers=0)
        ends=set(np.cumsum(cox_batch_sizes(len(train),32)).tolist());dest=private/f'fold_{fold}';dest.mkdir(exist_ok=True)
        for epoch in range(1,6):train_epoch(model,loader,optimizer,ends,device)
        r5=predict(model,data,device)
        old=np.load(ROOT/f'tests/40_transfer_alignment_stability/private/fold_{fold}/temporal.npz')
        np.testing.assert_allclose(r5,old['e5_risk'],rtol=1e-4,atol=2e-5)
        state=deepcopy(model.state_dict());opt=deepcopy(optimizer.state_dict())
        cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state(device)
        torch.save(dict(model=state,optimizer=opt,cpu_rng=cpu_rng,cuda_rng=cuda_rng),dest/'epoch5.pth')
        base_orders=None
        for arm in ARMS:
            model.load_state_dict(state);freeze(model,arm)
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4);optimizer.load_state_dict(deepcopy(opt))
            torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(cuda_rng,device)
            frozen=frozen_state(model,arm);predictions={'epoch5':r5};orders=[]
            for epoch in range(6,31):
                order,loss=train_epoch(model,loader,optimizer,ends,device);orders.append(order)
                if epoch not in [10,20,30]:continue
                risk=predict(model,data,device);predictions[f'epoch{epoch}']=risk
                print(f'Fold{fold} {arm} epoch{epoch} | training Cox={loss:.4f}',flush=True)
            if arm=='baseline':
                base_orders=orders;np.testing.assert_allclose(predictions['epoch30'],old['e30_risk'],rtol=1e-4,atol=2e-5)
            assert orders==base_orders,'Patient order changed across branches'
            after=frozen_state(model,arm)
            assert all(torch.equal(v,after[k]) for k,v in frozen.items()),'Frozen parameter changed'
            torch.save(model.state_dict(),dest/f'{arm}_epoch30.pth');np.savez_compressed(dest/f'{arm}_risks.npz',**predictions)
            for label,risk in predictions.items():
                for split,idx in [('train',train),('val',val)]:rows.append(dict(fold=fold,arm=arm,epoch=int(label[5:]),split=split,**metrics(risk[idx],cohort.iloc[idx],cohort.iloc[train])))
            audit.append(dict(fold=fold,arm=arm,frozen_module=MODULES.get(arm),frozen_parameters_unchanged=True,patient_orders_match=True,epoch5_replay=True,baseline_epoch30_replay=arm=='baseline',order_hashes=orders))
            print(f'Fold{fold} {arm} verified',flush=True)
        pd.DataFrame(rows).to_csv(out/'trajectory.csv',index=False)
        (out/'audit.json').write_text(json.dumps(audit,indent=2))
    frame=pd.DataFrame(rows);frame.groupby(['arm','epoch','split'],as_index=False).mean(numeric_only=True).drop(columns='fold').to_csv(out/'summary.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(folds=5,patients=721,events=251,seed=123,lr=1e-4,weight_decay=5e-4,dropout=.25,cox_batch_size=32,fork_epoch=5,total_epochs=30,arms=ARMS,initialization='new weights per fold; same diagnostic checkpoint for branches; no teacher/student initialization',optimizer='preserve common epoch5 Adam states, no reset',selection='fixed endpoints, no validation selection',freeze='requires_grad False only; dropout stays active'),indent=2))
    (out/'completed.json').write_text(json.dumps(dict(folds=5,branches=20,shared_warmups=5)))


if __name__=='__main__':main()
