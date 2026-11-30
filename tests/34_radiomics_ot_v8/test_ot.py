import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from ot_model import OTTeacher,transport


def test_transport_constraints_and_gradients():
    torch.set_num_threads(1);torch.manual_seed(12)
    sim=torch.randn(2,25,7,dtype=torch.double).tanh().requires_grad_()
    p=transport(sim)
    torch.testing.assert_close(p.sum(-1),torch.full((2,25),1/25,dtype=torch.double),atol=1e-4,rtol=0)
    torch.testing.assert_close(p.sum(-2),torch.full((2,7),1/7,dtype=torch.double),atol=1e-4,rtol=0)
    (p*torch.randn_like(p)).sum().backward()
    assert torch.isfinite(sim.grad).all() and sim.grad.abs().sum()>0


def test_matched_initialization_and_teacher_backward():
    ct=torch.randn(2,14);pa=torch.randn(2,25,1280)
    models=[]
    for mode in ['ot','softmax']:
        torch.manual_seed(123)
        model=OTTeacher(14,fusion_type='crossattention',feature_groups={str(i):[2*i,2*i+1] for i in range(7)},reader_mode=mode)
        models.append(model)
        model.eval();risk,_,_,weights=model(ct,pa,return_attention=True)
        torch.testing.assert_close(weights.sum(-1),torch.ones(2,25),atol=.003,rtol=0)
        if mode=='ot':torch.testing.assert_close(weights.sum(-2),torch.full((2,7),25/7),atol=.003,rtol=0)
        risk.sum().backward()
        for name in ['pa_branch.compression.0.weight','pa_branch.attention.0.weight','ct_encoders.0.0.weight','coattn.in_proj_weight','coattn.out_proj.weight']:
            grad=dict(model.named_parameters())[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0,name
    for key,value in models[0].state_dict().items():torch.testing.assert_close(value,models[1].state_dict()[key])
