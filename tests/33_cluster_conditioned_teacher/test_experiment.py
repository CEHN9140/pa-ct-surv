import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from grouped_model import GroupTeacher


def test_mask_permutation_and_gradients():
    torch.set_num_threads(1);torch.manual_seed(123)
    model=GroupTeacher(14,dropout=0.,feature_groups={str(k):[2*k,2*k+1] for k in range(7)})
    ct=torch.randn(2,14)
    pa=torch.randn(2,8,25,1025);pa[...,1024]=1
    pa[:,0,10:,1024]=0;pa[:,1,:,1024]=0
    model.eval()
    risk=model(ct,pa)[0]
    changed=pa.clone();changed[...,:1024][pa[...,1024]==0]=1000
    torch.testing.assert_close(risk,model(ct,changed)[0])
    torch.testing.assert_close(risk,model(ct,pa[:,torch.randperm(8)])[0],atol=1e-6,rtol=1e-5)
    risk.sum().backward()
    for prefix in ['compression','pa_score','pa_post','query','ct_encoders','cross','ct_score','fusion','group_score','risk_head']:
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for n,p in model.named_parameters() if n.startswith(prefix)),prefix


def test_sampling_and_eval_are_reproducible():
    import numpy as np
    import pandas as pd
    import data
    raw=torch.randn(240,1024)
    labels=np.repeat(np.arange(8),30)
    data.CACHE['synthetic']=(raw,[np.flatnonzero(labels==k) for k in range(8)])
    samples=pd.DataFrame(dict(pa_id=['synthetic'],case_id=['ct'],event=[1],time=[12.]))
    features=pd.DataFrame([[1.,2.]])
    source=data.GroupDataset(samples,features,[0])
    eval_loader=data.loader(source,batch_size=1,pin_memory=False)
    a=next(iter(eval_loader))[1];b=next(iter(eval_loader))[1]
    assert torch.equal(a,b) and a[...,1024].sum()==200
    training=data.loader(source,batch_size=1,shuffle=True,pin_memory=False)
    a=next(iter(training))[1];b=next(iter(training))[1]
    assert not torch.equal(a,b)
    model=GroupTeacher(2,feature_groups={'one':[0],'two':[1]})
    result=model(torch.randn(1,2),a)[0]
    assert result.shape==(1,) and torch.isfinite(result).all()
    del data.CACHE['synthetic']


def test_full_eval_covers_all_patches_and_preserves_weights():
    import numpy as np
    import pandas as pd
    import data
    raw=torch.randn(244,1024)
    groups=[np.arange(0,40),np.arange(40,44)]+[np.arange(44+40*k,84+40*k) for k in range(5)]+[np.array([],dtype=int)]
    data.CACHE['fulltest']=(raw,groups)
    samples=pd.DataFrame(dict(pa_id=['fulltest'],case_id=['ct'],event=[1],time=[12.]))
    source=data.GroupDataset(samples,pd.DataFrame([[1.,2.]]),[0])
    batches=data.full_eval_loader(source,batch_size=32,pin_memory=False)
    bag=next(iter(batches))[1]
    assert bag.shape==(1,8,40,1025) and bag[...,1024].sum()==244
    for k,indices in enumerate(groups):torch.testing.assert_close(bag[0,k,:len(indices),:1024],raw[indices])
    model=GroupTeacher(2,dropout=0.,feature_groups={'a':[0],'b':[1]}).eval()
    model.load_state_dict(model.state_dict(),strict=True)
    ct=torch.randn(1,2)
    prediction=model(ct,bag)[0]
    padded=torch.nn.functional.pad(bag,(0,0,0,11))
    torch.testing.assert_close(prediction,model(ct,padded)[0],atol=1e-6,rtol=1e-5)
    assert torch.equal(bag,next(iter(batches))[1])
    del data.CACHE['fulltest']
