"""Sampling changes training inputs, preserving complete evaluation bags."""
import numpy as np
import pandas as pd
import torch
from pathology_sampling import allocate, select_patches, SampledDataset, EpochLoader
from dataset import build_dataloader


def test_selection():
    labels=np.repeat(np.arange(8),[5,10,20,30,40,50,60,80])
    chosen=select_patches(len(labels),128,123,1,'example',labels)
    assert len(chosen)==128 and len(set(chosen))==128
    np.testing.assert_array_equal(np.bincount(labels[chosen],minlength=8),allocate(np.bincount(labels),128))
    np.testing.assert_array_equal(chosen,select_patches(len(labels),128,123,1,'example',labels))
    assert not np.array_equal(chosen,select_patches(len(labels),128,123,2,'example',labels))
    random=select_patches(len(labels),128,123,1,'example')
    assert len(random)==128 and len(set(random))==128
    np.testing.assert_array_equal(select_patches(20,128,123,1,'example'),np.arange(20))


def test_epoch_and_full_eval():
    class Source:
        def __init__(self):
            self.samples=pd.DataFrame({'patient':['example']})
            self.labels=[np.repeat(np.arange(8),32)]
            self.raw=torch.arange(256*1024,dtype=torch.float32).reshape(256,1024)
        def __getitem__(self,index):
            return self.raw,torch.tensor(1),torch.tensor(12.),'example'
    for mode in ('random','cluster'):
        source=Source()
        sampled=SampledDataset(source,[0],True,mode,128,123)
        loader=EpochLoader(build_dataloader(sampled,batch_size=1,num_workers=0,pin_memory=False))
        a=next(iter(loader))[0]
        b=next(iter(loader))[0]
        assert a.shape==(1,128,1024) and not torch.equal(a,b) and sampled.epoch==2
        sampled.training=False
        full=next(iter(loader))[0]
        assert full.shape==(1,256,1024) and sampled.epoch==2
        torch.testing.assert_close(full[0],source.raw,rtol=0,atol=0)
