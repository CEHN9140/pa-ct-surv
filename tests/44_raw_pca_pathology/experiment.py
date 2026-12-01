"""Capacity-controlled raw/PCA MIL diagnostics with unchanged risk sets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from sklearn.decomposition import PCA
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'tests/42_patch_projection_learning_rate'))
from run import (COHORT,Pa_Model,load_radiomics_cohort,load_path_feature,cv_splits,
                 seed_everything,train_epoch,predict,metrics)
from model.abmil_cox import ABMIL

EPOCHS=[0,1,3,5,10,20,30]


class FixedPCA(nn.Module):
    def __init__(self,pca):
        super().__init__();weight=torch.as_tensor(pca.components_,dtype=torch.float32)
        self.register_buffer('weight',weight.clone())
        self.register_buffer('bias',-weight@torch.as_tensor(pca.mean_,dtype=torch.float32))
    def forward(self,x):return F.linear(x,self.weight,self.bias)


def fit_pca(bags,train,n_components=512):
    patches=torch.cat([bags[int(i)] for i in train]).numpy()
    if not np.isfinite(patches).all():raise ValueError('Nonfinite PCA fit patches')
    return PCA(n_components=n_components,svd_solver='randomized',random_state=123,iterated_power=4,n_oversamples=20).fit(patches)


def build_model(arm,pca=None):
    model=Pa_Model(model_name='abmil',feature_dim=1280,abmil_dropout=.25,l2_normalize=False)
    if arm=='raw_direct':
        model.mil=ABMIL(in_dim=1280,hidden_dim=1280,attention_dim=51,post_hidden_dim=102,dropout=.25)
        model.mil.compression=nn.Dropout(.25)
    elif arm=='fixed_pca':
        if pca is None:raise ValueError('PCA required')
        model.mil.compression=nn.Sequential(FixedPCA(pca),nn.Dropout(.25))
    elif arm!='learned_projection':raise ValueError(arm)
    return model


def parameter_counts(model):
    downstream=sum(p.numel() for name,p in model.named_parameters() if not name.startswith('mil.compression.'))
    return dict(total_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),downstream_trainable=downstream)


def baseline_risks(cohort,fold,epoch):
    from dataset import cox_batch_sizes
    steps=epoch*len(cox_batch_sizes(int(cohort.split.ne(fold).sum()),32))
    folder=ROOT/f'tests/35_pathology_early_steps/results/fold_{fold}/step_{steps:04d}'
    frames=[]
    for split in ['train','val']:
        frame=pd.read_csv(folder/f'{split}_predictions.csv',dtype={'case_id':str}).set_index('case_id')
        expected=cohort[cohort.split.eq(fold) if split=='val' else cohort.split.ne(fold)].set_index('pa_id')
        assert set(frame.index)==set(expected.index) and frame.index.is_unique
        ref=expected.loc[frame.index];assert np.array_equal(frame['dfs.status'],ref.event) and np.allclose(frame['dfs.month'],ref.time)
        frames.append(frame.risk_score)
    return pd.concat(frames).loc[cohort.pa_id].to_numpy()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['raw_direct','fixed_pca'],required=True);arm=parser.parse_args().arm
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);device=torch.device('cuda:0');print(arm,torch.cuda.get_device_name(0),flush=True)
    out=HERE/'results'/arm;private=HERE/'private'/arm;out.mkdir(parents=True,exist_ok=True);private.mkdir(parents=True,exist_ok=True)
    cohort=load_radiomics_cohort(COHORT);bags=[load_path_feature(p,1280) for p in cohort.pa_path]
    assert len(cohort)==721 and int(cohort.event.sum())==251 and all(tuple(b.shape)==(25,1280) for b in bags)
    class Data(Dataset):
        def __len__(self):return len(cohort)
        def __getitem__(self,i):
            p=cohort.iloc[i];return bags[i],torch.tensor(p.event,dtype=torch.float32),torch.tensor(p.time,dtype=torch.float32),p.pa_id
    data=Data();rows=[];audits=[];losses=[]
    for fold,(train,val) in enumerate(cv_splits(cohort)):
        seed_everything(123);dest=private/f'fold_{fold}';dest.mkdir(exist_ok=True)
        pca=fit_pca(bags,train) if arm=='fixed_pca' else None
        reference=build_model('learned_projection');reference_count=parameter_counts(reference)['downstream_trainable']
        common_cpu=torch.get_rng_state();common_cuda=torch.cuda.get_rng_state(device)
        seed_everything(123);model=build_model(arm,pca).to(device);counts=parameter_counts(model)
        if arm=='fixed_pca':
            for name in ['attention','post_compression','risk_head']:
                for key,value in getattr(reference.mil,name).state_dict().items():
                    torch.testing.assert_close(value,getattr(model.mil,name).state_dict()[key].cpu(),atol=0.,rtol=0.)
        torch.set_rng_state(common_cpu);torch.cuda.set_rng_state(common_cuda,device)
        if arm=='raw_direct':assert abs(counts['downstream_trainable']/reference_count-1)<.01
        else:
            assert counts['downstream_trainable']==reference_count
            check=bags[int(train[0])].numpy();projected=model.mil.compression[0](torch.from_numpy(check).to(device)).detach().cpu().numpy()
            np.testing.assert_allclose(projected,pca.transform(check),rtol=1e-4,atol=5e-5)
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
        values={};orders=[];frozen={k:v.detach().cpu().clone() for k,v in model.mil.compression.state_dict().items()}
        def record(epoch):
            risk=predict(model,data,'pathology',device);values[f'epoch{epoch}']=risk
            for split,idx in [('train',train),('val',val)]:rows.append(dict(arm=arm,fold=fold,epoch=epoch,split=split,**metrics(risk[idx],cohort.iloc[idx],cohort.iloc[train])))
            print(f'{arm} fold{fold} epoch{epoch} | Val C={rows[-1]["cindex"]:.4f} EE={rows[-1]["EE"]:.4f}',flush=True)
        record(0)
        for epoch in range(1,31):
            order,loss=train_epoch(model,data,train,optimizer,'pathology',device);orders.append(order)
            losses.append(dict(fold=fold,epoch=epoch,cox_loss=loss[0]))
            if epoch in EPOCHS:record(epoch)
        after=model.mil.compression.state_dict();assert all(torch.equal(v,after[k].cpu()) for k,v in frozen.items())
        old_orders=json.loads((ROOT/f'tests/35_pathology_early_steps/results/fold_{fold}/patient_orders.json').read_text())
        assert orders==[hashlib.sha256('\n'.join(ids).encode()).hexdigest() for ids in old_orders],'Risk-set patient orders changed'
        np.savez_compressed(dest/'risks.npz',**values);torch.save(model.state_dict(),dest/'epoch30.pth')
        audit=dict(fold=fold,arm=arm,**counts,reference_downstream=reference_count,compression_fixed=True,train_patients=len(train),validation_patients=len(val),patient_orders_match_original=True,patient_order_hashes=orders)
        if pca is not None:
            audit.update(pca_fit_patch_count=sum(len(bags[int(i)]) for i in train),pca_fit_patient_hash=hashlib.sha256('\n'.join(cohort.iloc[train].pa_id).encode()).hexdigest(),pca_validation_overlap=0,explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()),pca_components=512,pca_solver='randomized, seed123, iterated_power4, oversamples20')
            np.savez_compressed(dest/'pca.npz',components=pca.components_,mean=pca.mean_,explained_variance_ratio=pca.explained_variance_ratio_)
        audits.append(audit)
        pd.DataFrame(rows).to_csv(out/'trajectory.csv',index=False);pd.DataFrame(losses).to_csv(out/'losses.csv',index=False)
        (out/'audit.json').write_text(json.dumps(audits,indent=2))
    frame=pd.DataFrame(rows);frame.groupby(['arm','epoch','split'],as_index=False).mean(numeric_only=True).drop(columns='fold').to_csv(out/'summary.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(arm=arm,folds=5,seed=123,patients=721,events=251,epochs=30,record_epochs=EPOCHS,lr=1e-4,weight_decay=5e-4,dropout=.25,cox_batch_size=32,selection='fixed epoch30, no validation selection',pca='training-only centered PCA, no scaling/whitening/ReLU',input='EAGLE Top25 raw1280; not UNI'),indent=2))
    (out/'completed.json').write_text(json.dumps(dict(folds=5,training_fits=5)))


if __name__=='__main__':main()
