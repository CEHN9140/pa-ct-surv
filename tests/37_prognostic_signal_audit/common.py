from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from dataset import RadiomicsDataset,load_path_feature,build_dataloader,cox_batch_sizes
from loss import cox_loss
from sksurv.metrics import concordance_index_censored
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
COHORT=ROOT/'data/pact_v8/eagle_top25/all_label_roi64.csv'
FEATURE=Path('/home/gly001/cqj/data/lung_cancer/ct/radiomics/features_filtered.csv')
BASE='eagle_top25_radiomics_crossattention_class_pal20_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4'
PA='eagle_top25_virchow2_cls_raw_cv5_roi64_abmil_cox_dropout0.25_epochs30_coxbs32_lr1e-4_wd5e-4'
CT='radiomics_deepsurv_dropout0.25_epochs30_bs32_lr1e-4_wd5e-4'


def pairs(risk,time,event):
    r=np.asarray(risk);t=np.asarray(time);e=np.asarray(event,dtype=bool)
    mask=e[:,None]&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&~e[None,:]))
    i,j=np.where(mask);d=r[i]-r[j]
    return pd.DataFrame(dict(i=i,j=j,type=np.where(e[j],'EE','EC'),credit=(d>1e-8).astype(float)+.5*(abs(d)<=1e-8),margin=d,gap=t[j]-t[i]))


def calibrate(values,training):
    mean=float(np.mean(training));sd=float(np.std(training))
    if not np.isfinite(sd) or sd<1e-8:raise ValueError('Degenerate teacher risk scale')
    return (np.asarray(values)-mean)/sd,mean,sd


class PaData(RadiomicsDataset):
    def __init__(self,samples,features,train_indices,bags):
        super().__init__(samples,features,train_indices);self.bags=bags
    def __getitem__(self,index):
        ct,e,t,case=super().__getitem__(index)
        return ct,self.bags[index],e,t,case


def predict(model,data,indices,device):
    loader=build_dataloader(data,indices,batch_size=32,num_workers=0,pin_memory=False)
    risks=[];model.eval()
    with torch.no_grad():
        for ct,pa,_,_,_ in loader:risks.extend(model(ct.to(device),pa.to(device))[0].cpu().tolist())
    return np.asarray(risks)


def train_teacher(model,data,indices,device,epochs,stop=None):
    """Matched32-patient Cox+10PAMT; STOP selects epochs only when supplied."""
    loader=build_dataloader(data,indices,batch_size=1,shuffle=True,num_workers=0)
    ends=set(np.cumsum(cox_batch_sizes(len(indices),32)).tolist())
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
    best=-np.inf;best_epoch=0;wait=0
    for epoch in range(1,epochs+1):
        model.train();optimizer.zero_grad();rr=[];tt=[];ee=[];aa=[]
        for position,(ct,pa,e,t,_) in enumerate(loader,1):
            out=model(ct.to(device),pa.to(device));rr.append(out[0]);aa.append(out[-1]);tt.append(t.to(device));ee.append(e.to(device))
            if position not in ends:continue
            loss=cox_loss(torch.cat(rr),torch.cat(tt),torch.cat(ee))+10*torch.stack(aa).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Teacher training nonfinite')
            loss.backward();optimizer.step();optimizer.zero_grad();rr=[];tt=[];ee=[];aa=[]
        if stop is not None:
            risk=predict(model,data,stop,device);part=data.samples.iloc[stop]
            c=concordance_index_censored(part.event.to_numpy(bool),part.time,risk)[0]
            print(f'Teacher epoch{epoch} STOP C={c:.4f}',flush=True)
            if c>best:best=c;best_epoch=epoch;wait=0
            else:wait+=1
            if wait>=10:break
    return best_epoch if stop is not None else epochs
