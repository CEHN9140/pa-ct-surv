import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]));sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from models import ee_rank,AdaptiveTeacher


def test_ee_only_ignores_censored_and_event_time_ties():
    r=torch.tensor([1.,0.,99.,2.],requires_grad=True)
    t=torch.tensor([1.,2.,3.,1.]);e=torch.tensor([1,1,0,1])
    expected=torch.nn.functional.softplus(torch.tensor([-1.,-2.])).mean()
    torch.testing.assert_close(ee_rank(r,t,e),expected)
    ee_rank(r,t,e).backward();assert r.grad[2]==0 and r.grad[0]<0 and r.grad[1]>0
    x=torch.randn(3,requires_grad=True);loss=ee_rank(x,torch.ones(3),torch.ones(3));loss.backward();assert x.grad.abs().sum()==0


def test_gate_initialization_shared_and_both_branches_train():
    torch.set_num_threads(1);ct=torch.randn(2,7);pa=torch.randn(2,25,1280)
    models=[]
    for adaptive in [False,True]:
        torch.manual_seed(123)
        model=AdaptiveTeacher(7,fusion_type='crossattention',feature_groups={str(i):[i] for i in range(7)},adaptive=adaptive).eval()
        risk,ct_r,pa_r=model(ct,pa);torch.testing.assert_close(risk,(ct_r+pa_r)/2)
        risk.sum().backward()
        for name in ['pa_branch.compression.0.weight','pa_branch.risk_head.weight','ct_encoders.0.0.weight','ct_risk.weight','coattn.in_proj_weight']:
            g=dict(model.named_parameters())[name].grad;assert g is not None and g.abs().sum()>0,name
        if adaptive:assert model.gate[-1].weight.grad.abs().sum()>0
        models.append(model)
    for key,v in models[0].state_dict().items():torch.testing.assert_close(v,models[1].state_dict()[key])


def test_gradient_logging_does_not_change_update(tmp_path):
    from types import SimpleNamespace
    from model.radiomics import DeepSurv
    from run import instrumented_train
    from ct_train import train_ct
    x=torch.randn(4,7);event=torch.tensor([1,0,1,1]);time=torch.arange(1,5).float();batch=[(x,event,time,list('abcd'))]
    targets=dict(zip('abcd',[1.,-1.,2.,0.]))
    args=SimpleNamespace(num_epochs=1,patience=0,alpha_kd=10.,kd_temperature=4.,distill_mode='listwise_kd')
    models=[]
    for monitored in [False,True]:
        torch.manual_seed(123);model=DeepSurv(7,dropout=.25);folder=tmp_path/str(monitored);folder.mkdir()
        fn=instrumented_train if monitored else train_ct
        fn(model,batch,batch,torch.optim.Adam(model.parameters(),lr=1e-4),args,torch.device('cpu'),0,folder,targets);models.append(model)
    for k,v in models[0].state_dict().items():torch.testing.assert_close(v,models[1].state_dict()[k])
