"""Epoch-zero/first-epoch step diagnostics with fixed eval Train and Val."""
from contextlib import redirect_stdout,redirect_stderr
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from dataset import Path_Dataset,build_dataloader,cv_splits,cox_batch_sizes
from model.build import Pa_Model
from loss import cox_loss
from utils import seed_everything
from sksurv.metrics import concordance_index_censored


class Cached(Dataset):
    def __init__(self):
        source=Path_Dataset(ROOT/'data/pact_v8/eagle_top25',64,1280)
        self.samples=source.samples
        self.items=[source[i] for i in range(len(source))]
    def __len__(self):return len(self.items)
    def __getitem__(self,i):return self.items[i]


def pair_metrics(risk,time,event):
    risk,time,event=np.asarray(risk),np.asarray(time),np.asarray(event,dtype=bool)
    comparable=event[:,None]&((time[:,None]<time[None,:])|((time[:,None]==time[None,:])&~event[None,:]))
    diff=risk[:,None]-risk[None,:]
    credit=(diff>1e-8).astype(float)+.5*(np.abs(diff)<=1e-8)
    result={}
    for label,mask in [('EE',comparable&event[None,:]),('EC',comparable&~event[None,:]),('EE_gap24',comparable&event[None,:]&((time[None,:]-time[:,None])>24))]:
        result[label+'_pairs']=int(mask.sum())
        result[label+'_cindex']=float(credit[mask].mean()) if mask.any() else float('nan')
    return result


def snapshot(model,loaders,device,directory,fold,epoch,step):
    """Evaluation must not consume the training sampler/dropout RNG stream."""
    directory.mkdir(parents=True,exist_ok=True)
    training=model.training;rows=[]
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    try:
        with torch.random.fork_rng(devices=devices),torch.no_grad():
            model.eval()
            for split,loader in loaders.items():
                risks=[];events=[];times=[];ids=[]
                for x,e,t,patient in loader:
                    risks.append(model(x.to(device))[0].cpu().reshape(-1))
                    events.append(e);times.append(t);ids.extend(patient)
                r,e,t=map(torch.cat,(risks,events,times))
                frame=pd.DataFrame({'case_id':ids,'dfs.status':e.numpy(),'dfs.month':t.numpy(),'risk_score':r.numpy()})
                frame.to_csv(directory/f'{split}_predictions.csv',index=False)
                rows.append(dict(fold=fold,epoch=epoch,step=step,split=split,
                    cindex=concordance_index_censored(e.numpy().astype(bool),t.numpy(),r.numpy())[0],
                    cox_loss=float(cox_loss(r,t,e)),risk_mean=float(r.mean()),risk_sd=float(r.std(unbiased=False)),
                    **pair_metrics(r.numpy(),t.numpy(),e.numpy())))
    finally:model.train(training)
    return rows


def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    result=HERE/'results';checkpoints=HERE/'checkpoints';log=HERE/'training.log'
    if log.exists() or result.exists() or checkpoints.exists():raise FileExistsError('Existing diagnostics; refusing overwrite')
    result.mkdir();checkpoints.mkdir()
    with log.open('x',buffering=1) as stream,redirect_stdout(stream),redirect_stderr(stream):
        torch.set_num_threads(1);device=torch.device('cuda:0')
        source=Cached();print(f'Cached {len(source)} EAGLE Top25 bags | GPU {torch.cuda.get_device_name(0)}',flush=True)
        config=dict(model='EAGLE Top25 Virchow2 CLS + ordinary ABMIL, raw features',seed=123,
            lr=1e-4,weight_decay=5e-4,dropout=.25,cox_batch_size=32,epochs=30,early_stopping=False,
            schedule='epoch0; epoch1 steps1,2,4,8,12,end; all later epoch ends',
            selection='none; fixed30epochs; diagnostic only; validation does not alter training',
            initialization='new downstream weights; fixed public patch features',
            eval='same-checkpoint eval-mode full Train/Val; RNG state restored after evaluation',
            cohort_sha256=hashlib.sha256((ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv').read_bytes()).hexdigest())
        (result/'run_config.json').write_text(json.dumps(config,indent=2))
        rows=[]
        for fold,(train_idx,val_idx) in enumerate(cv_splits(source.samples)):
            seed_everything(123)
            model=Pa_Model(model_name='abmil',feature_dim=1280,abmil_dropout=.25,l2_normalize=False).to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
            train_loader=build_dataloader(source,train_idx,batch_size=1,shuffle=True,num_workers=0)
            loaders={split:build_dataloader(source,idx,batch_size=32,num_workers=0) for split,idx in [('train',train_idx),('val',val_idx)]}
            folder=result/f'fold_{fold}';step=0
            def record(epoch):
                records=snapshot(model,loaders,device,folder/f'step_{step:04d}',fold,epoch,step)
                rows.extend(records);pd.DataFrame(rows).to_csv(result/'trajectory.csv',index=False)
                print(f'Fold {fold} | Epoch {epoch} | Step {step} | '+ ' | '.join(f'{r["split"]} C={r["cindex"]:.4f} Cox={r["cox_loss"]:.4f} EE={r["EE_cindex"]:.4f}' for r in records),flush=True)
            record(0)
            ends=set(np.cumsum(cox_batch_sizes(len(train_idx),32)).tolist())
            (folder/'risk_sets.json').write_text(json.dumps({'sizes':cox_batch_sizes(len(train_idx),32)}))
            orders=[]
            for epoch in range(1,31):
                model.train();optimizer.zero_grad();risks=[];events=[];times=[];order=[];within=0
                for pos,(x,e,t,ids) in enumerate(train_loader,1):
                    order.extend(ids);risks.append(model(x.to(device))[0]);events.append(e.to(device));times.append(t.to(device))
                    if pos not in ends:continue
                    loss=cox_loss(torch.cat(risks),torch.cat(times),torch.cat(events))
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                    loss.backward();optimizer.step();optimizer.zero_grad();step+=1;within+=1
                    risks=[];events=[];times=[]
                    if epoch==1 and within in {1,2,4,8,12} and pos!=len(train_idx):record(epoch)
                orders.append(order);record(epoch)
            dest=checkpoints/f'fold_{fold}';dest.mkdir()
            torch.save(model.state_dict(),dest/'last_model.pth')
            (folder/'patient_orders.json').write_text(json.dumps(orders))
        df=pd.DataFrame(rows)
        df.groupby(['epoch','step','split'],as_index=False).mean(numeric_only=True).drop(columns=['fold']).to_csv(result/'trajectory_mean.csv',index=False)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        means=df.groupby(['step','split'],as_index=False).mean(numeric_only=True)
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for axis,column in zip(axes.flat,['cindex','cox_loss','EE_cindex','risk_sd']):
            for split in ['train','val']:
                part=means[means.split==split]
                axis.plot(part.step,part[column],label=split)
            axis.set(xlabel='Optimizer step',ylabel=column,xscale='symlog');axis.legend();axis.grid(alpha=.2)
        fig.tight_layout();fig.savefig(result/'trajectory.png',dpi=180);plt.close(fig)
        (result/'completed.json').write_text(json.dumps(dict(folds=5,epochs=30,patients=len(source),events=int(source.samples.event.sum()))))
        print('All five folds completed',flush=True)


if __name__=='__main__':main()
