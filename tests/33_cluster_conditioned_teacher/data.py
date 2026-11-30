"""Validated raw UNI caches; resample within each cluster only during training."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from dataset import RadiomicsDataset,load_path_feature,build_dataloader
from pathology_sampling import sha256

CACHE={}
CLUSTERS=Path(__file__).resolve().parents[2]/'data/pact_v8/trident_uni/cluster8'


def prepare(samples):
    if CACHE:return
    small=empty=0
    for row in samples.itertuples():
        raw=load_path_feature(row.pa_path,1024)
        with np.load(CLUSTERS/f'{row.pa_id}.npz',allow_pickle=False) as saved:
            labels=saved['labels'];meta=json.loads(str(saved['metadata']))
        if (meta['source']!=str(Path(row.pa_path).resolve()) or meta['source_sha256']!=sha256(row.pa_path)
            or meta['n_patches']!=len(raw) or meta['dimension']!=1024 or not meta['cluster_input_l2']
            or meta['n_clusters_requested']!=8 or labels.shape!=(len(raw),) or labels.dtype!=np.int32
            or (labels<0).any() or (labels>=8).any()
            or hashlib.sha256(labels.tobytes()).hexdigest()!=meta['labels_sha256']):
            raise ValueError(f'Invalid cluster cache {row.pa_id}')
        groups=[np.flatnonzero(labels==k) for k in range(8)]
        small+=sum(0<len(g)<25 for g in groups);empty+=sum(len(g)==0 for g in groups)
        CACHE[str(row.pa_id)]=(raw,groups)
    print(f'Validated {len(CACHE)} raw UNI bags; groups with 1..24 patches={small}; empty groups={empty}',flush=True)


class GroupDataset(RadiomicsDataset):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        prepare(self.samples)

    def __getitem__(self,index):
        return self.item(index,0)

    def item(self,index,epoch,full=False):
        ct,event,time,case=super().__getitem__(index)
        patient=str(self.samples.iloc[index].pa_id)
        raw,groups=CACHE[patient]
        digest=hashlib.sha256(f'123|{epoch}|{patient}'.encode()).digest()
        rng=np.random.default_rng(int.from_bytes(digest[:16],'little'))
        count=max(len(g) for g in groups) if full else 25
        bag=torch.zeros(8,count,1025)
        for k,indices in enumerate(groups):
            selected=indices if full else rng.choice(indices,min(25,len(indices)),replace=False)
            n=len(selected)
            bag[k,:n,:1024]=raw[selected]
            bag[k,:n,1024]=1
        return ct,bag,event,time,case


class View(Dataset):
    def __init__(self,source,indices):self.source,self.indices,self.epoch=source,list(indices),0
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):return self.source.item(self.indices[index],self.epoch)


class EpochLoader:
    def __init__(self,loader):self.loader=loader;self.dataset=loader.dataset
    def __len__(self):return len(self.loader)
    def __iter__(self):
        self.dataset.epoch+=1
        return iter(self.loader)


def loader(source,indices=None,shuffle=False,**kwargs):
    view=View(source,range(len(source)) if indices is None else indices)
    result=build_dataloader(view,shuffle=shuffle,**kwargs)
    return EpochLoader(result) if shuffle else result


class FullView(View):
    def __getitem__(self,index):return self.source.item(self.indices[index],0,full=True)


def full_eval_loader(source,indices=None,shuffle=False,**kwargs):
    if shuffle:return loader(source,indices,shuffle=True,**kwargs)
    view=FullView(source,range(len(source)) if indices is None else indices)
    kwargs['batch_size']=1
    return build_dataloader(view,shuffle=False,**kwargs)
