import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from diagnose import snapshot,pair_metrics
from sksurv.metrics import concordance_index_censored


def test_pair_decomposition_and_ties():
    r=np.array([3.,2.,2.,1.]);t=np.array([1.,2.,2.,4.]);e=np.array([1,1,0,1])
    out=pair_metrics(r,t,e)
    numerator=sum(out[k+'_cindex']*out[k+'_pairs'] for k in ['EE','EC'])
    denominator=sum(out[k+'_pairs'] for k in ['EE','EC'])
    assert abs(numerator/denominator-concordance_index_censored(e.astype(bool),t,r)[0])<1e-12


def test_snapshot_preserves_rng_and_training_trajectory(tmp_path):
    from torch.utils.data import TensorDataset,DataLoader
    from model.build import Pa_Model
    from loss import cox_loss
    torch.set_num_threads(1);torch.manual_seed(123)
    x=torch.randn(4,25,1280);e=torch.tensor([1,0,1,1]);t=torch.tensor([1.,2.,3.,4.])
    data=[(x[i],e[i],t[i],str(i)) for i in range(4)]
    loader=DataLoader(data,batch_size=4)
    model=Pa_Model('abmil',feature_dim=1280,abmil_dropout=.25)
    model.train();rng=torch.get_rng_state().clone()
    parameters={k:v.clone() for k,v in model.state_dict().items()}
    records=snapshot(model,{'train':loader,'val':loader},torch.device('cpu'),tmp_path,0,0,0)
    assert model.training and torch.equal(rng,torch.get_rng_state())
    for k,v in model.state_dict().items():torch.testing.assert_close(v,parameters[k])
    assert records[0]['cindex']==records[1]['cindex']
    r=model(x)[0];loss=cox_loss(r,t,e);loss.backward()
    grads=[p.grad.clone() for p in model.parameters()]
    model.zero_grad();torch.set_rng_state(rng)
    r2=model(x)[0];cox_loss(r2,t,e).backward()
    torch.testing.assert_close(r,r2)
    for p,g in zip(model.parameters(),grads):torch.testing.assert_close(p.grad,g)
