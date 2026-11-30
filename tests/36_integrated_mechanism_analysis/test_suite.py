import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from models import Hierarchical,unbalanced_plan,centered_mse,matched_loss


def test_hierarchy_masks_permutation_and_gradients():
    torch.set_num_threads(1)
    pa=torch.randn(2,8,31,1025);pa[...,1024]=1;pa[:,0,5:,1024]=0;pa[:,1,:,1024]=0
    for only in [True,False]:
        model=Hierarchical(7,feature_groups={str(i):[i] for i in range(7)},dropout=0.,pathology_only=only).eval()
        ct=torch.randn(2,7);r=model(ct,pa)[0]
        torch.testing.assert_close(r,model(ct,pa[:,torch.randperm(8)])[0],atol=1e-6,rtol=1e-5)
        r.sum().backward();assert model.pa_score[0].weight.grad.abs().sum()>0
        if not only:assert model.cross.in_proj_weight.grad.abs().sum()>0


def test_unbalanced_centering_and_gradient_matching():
    sim=torch.randn(2,25,7).tanh().requires_grad_();plan=unbalanced_plan(sim)
    assert torch.isfinite(plan).all() and (plan>0).all()
    (plan*torch.randn_like(plan)).sum().backward();assert sim.grad.abs().sum()>0
    s=torch.randn(9,requires_grad=True);t=torch.randn(9)
    torch.testing.assert_close(centered_mse(s,t),centered_mse(s+15,t-7),atol=1e-5,rtol=1e-5)
    loss=((s-t)**2).mean()*.1;ref=((s-t)**2).mean()
    matched,scale=matched_loss(loss,ref,s)
    torch.testing.assert_close(torch.autograd.grad(matched,s)[0],torch.autograd.grad(ref,s)[0])


def test_student_full_lists_stay_training_only(tmp_path):
    from run_arm import student_trainer
    from dataset import RadiomicsDataset,build_dataloader
    from model.radiomics import DeepSurv
    from types import SimpleNamespace
    samples=pd.DataFrame(dict(case_id=[str(i) for i in range(14)],event=[1,0]*7,time=np.arange(1,15)))
    features=pd.DataFrame(np.random.default_rng(123).normal(size=(14,7)))
    source=RadiomicsDataset(samples,features,np.arange(10))
    train=build_dataloader(source,np.arange(10),batch_size=4,shuffle=True,merge_tail=True,pin_memory=False)
    val=build_dataloader(source,np.arange(10,14),batch_size=4,pin_memory=False)
    for arm in ['centered_mse','kl128','klfull','kl_matched']:
        folder=tmp_path/arm;folder.mkdir()
        args=SimpleNamespace(num_epochs=1,patience=0,alpha_kd=10.,kd_temperature=8.,distill_mode='mse' if arm=='centered_mse' else 'listwise_kd')
        model=DeepSurv(7)
        student_trainer(arm,model,train,val,torch.optim.Adam(model.parameters(),lr=1e-4),args,torch.device('cpu'),0,folder,{str(i):float(i)/10 for i in range(10)})
        if arm in ['kl128','klfull']:
            assert (pd.read_csv(folder/'kd_diagnostics.csv').kd_patients==10).all()
