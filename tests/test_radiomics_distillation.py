import pandas as pd
import pytest

from ct_radiomics_train import load_training_risks


def test_training_targets_follow_patient_id_and_exclude_held_out(tmp_path):
    training = pd.DataFrame({'case_id': ['002', '001'], 'event': [1, 0], 'time': [2., 5.]})
    targets = pd.DataFrame({'case_id': ['001', '002'], 'dfs.status': [0, 1],
                            'dfs.month': [5., 2.], 'risk_score': [1., -1.]})
    path = tmp_path / 'train_predictions.csv'
    targets.to_csv(path, index=False)
    assert load_training_risks(path, training) == {'002': -1., '001': 1.}
    for column, value in [('case_id', '003'), ('case_id', '001'), ('dfs.status', 0),
                          ('dfs.month', 5.), ('risk_score', float('inf'))]:
        invalid = targets.copy()
        invalid.loc[1, column] = value
        invalid.to_csv(path, index=False)
        with pytest.raises(ValueError):
            load_training_risks(path, training)


def test_kd_only_takes_the_teacher_gradient_without_cox(tmp_path):
    from types import SimpleNamespace
    import torch
    from ct_train import train_ct
    from loss import risk_set_listwise_kd

    x = torch.tensor([[-1.], [0.], [1.]])
    event = torch.ones(3, dtype=torch.long)
    time = torch.tensor([1., 2., 3.])
    batch = [(x, event, time, ['a', 'b', 'c'])]
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False), torch.nn.Flatten(0))
    model[0].weight.data.fill_(0.2)
    teacher = torch.tensor([-2., 0., 2.])
    weight = model[0].weight
    grad, = torch.autograd.grad(5 * risk_set_listwise_kd(model(x), teacher, time, event), weight)
    expected = weight.detach().clone() - .1 * grad
    train_ct(model, batch, batch, torch.optim.SGD(model.parameters(), lr=.1),
             SimpleNamespace(alpha_kd=5., kd_only=True, num_epochs=1, patience=0),
             torch.device('cpu'), 0, tmp_path, dict(zip(['a','b','c'], teacher.tolist())))
    torch.testing.assert_close(weight, expected)


def test_pointwise_mse_combines_with_cox_and_matches_manual_update(tmp_path):
    from types import SimpleNamespace
    import torch
    from ct_train import train_ct
    from loss import mse_distill_loss, survival_loss

    x=torch.tensor([[-1.],[0.],[1.]])
    event=torch.tensor([1,0,1]);time=torch.tensor([1.,2.,3.])
    batch=[(x,event,time,['a','b','c'])]
    model=torch.nn.Sequential(torch.nn.Linear(1,1),torch.nn.Flatten(0))
    model[0].weight.data.fill_(.2);model[0].bias.data.fill_(.1)
    teacher=torch.tensor([-2.,1.,3.])
    loss=survival_loss(model(x),time,event)+5*mse_distill_loss(model(x),teacher)
    grads=torch.autograd.grad(loss,tuple(model.parameters()))
    expected=[p.detach().clone()-.01*g for p,g in zip(model.parameters(),grads)]
    train_ct(model,batch,batch,torch.optim.SGD(model.parameters(),lr=.01),
             SimpleNamespace(alpha_kd=5.,distill_mode='mse',kd_only=False,num_epochs=1,patience=0),
             torch.device('cpu'),0,tmp_path,dict(zip(['a','b','c'],teacher.tolist())))
    for p,want in zip(model.parameters(),expected):torch.testing.assert_close(p,want)


def test_nondefault_temperature_reaches_training_gradient(tmp_path):
    from types import SimpleNamespace
    import torch
    from ct_train import train_ct
    from loss import risk_set_listwise_kd,survival_loss
    x=torch.tensor([[-1.],[0.],[1.]])
    event=torch.tensor([1,0,1]);time=torch.tensor([1.,2.,3.])
    batch=[(x,event,time,['a','b','c'])]
    model=torch.nn.Sequential(torch.nn.Linear(1,1),torch.nn.Flatten(0))
    teacher=torch.tensor([-2.,1.,3.])
    loss=survival_loss(model(x),time,event)+10*risk_set_listwise_kd(model(x),teacher,time,event,temperature=4.)
    grads=torch.autograd.grad(loss,tuple(model.parameters()))
    expected=[p.detach().clone()-.01*g for p,g in zip(model.parameters(),grads)]
    train_ct(model,batch,batch,torch.optim.SGD(model.parameters(),lr=.01),
             SimpleNamespace(alpha_kd=10.,distill_mode='listwise_kd',kd_temperature=4.,num_epochs=1,patience=0),
             torch.device('cpu'),0,tmp_path,dict(zip(['a','b','c'],teacher.tolist())))
    for p,want in zip(model.parameters(),expected):torch.testing.assert_close(p,want)
