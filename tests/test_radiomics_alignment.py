"""Radiomics alignment uses projected tokens and enters the actual Cox update."""
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader, TensorDataset
from model.radiomics import RadiomicsTeacher
from loss.pamt_alignment import pamt_alignment_loss
from pact_train import train_pact


def test_alignment_value_gradients_and_disabled_compatibility():
    torch.manual_seed(123)
    groups={f'group{i}':[i] for i in range(7)}
    kwargs=dict(input_dim=7,fusion_type='crossattention',dropout=0.,feature_groups=groups)
    baseline=RadiomicsTeacher(**kwargs).eval()
    model=RadiomicsTeacher(**kwargs,alignment_topk=2).eval()
    model.load_state_dict(baseline.state_dict())
    ct=torch.randn(4,7);pa=torch.randn(4,25,1280)
    output=model(ct,pa)
    assert len(output)==4
    torch.testing.assert_close(output[0],baseline(ct,pa)[0],rtol=0,atol=0)
    q=model.pa_projection(model.pa_branch.compression(pa))
    tokens=torch.stack([e(ct[:,ix]) for e,ix in zip(model.ct_encoders,groups.values())],dim=1)
    torch.testing.assert_close(output[-1],pamt_alignment_loss(q,tokens,topk=2))
    output[-1].backward()
    for module in [model.pa_projection[0],model.pa_branch.compression[0],*[e[0] for e in model.ct_encoders]]:
        assert module.weight.grad is not None and module.weight.grad.abs().sum()>0


def test_trainer_applies_alignment(tmp_path,capsys):
    from copy import deepcopy
    torch.manual_seed(123)
    model=RadiomicsTeacher(7,'crossattention',0.,feature_groups={str(i):[i] for i in range(7)},alignment_topk=2)
    baseline=deepcopy(model)
    data=TensorDataset(torch.randn(4,7),torch.randn(4,25,1280),torch.tensor([1,0,1,1]),torch.tensor([1.,2.,3.,4.]),torch.arange(4))
    loader=DataLoader(data,batch_size=1)
    for weight,net in [(0.,baseline),(1.,model)]:
        dest=tmp_path/str(weight);dest.mkdir()
        args=SimpleNamespace(cox_batch_size=4,num_epochs=1,patience=0,lambda_ct=0.,lambda_pa=0.,alignment_weight=weight)
        opt=torch.optim.SGD(net.parameters(),lr=.001)
        train_pact(net,loader,loader,opt,args,torch.device('cpu'),0,dest)
    assert not torch.equal(model.ct_encoders[0][0].weight,baseline.ct_encoders[0][0].weight)
    log=capsys.readouterr().out
    assert 'PAMT Align:' in log and 'Val Total Loss:' in log
