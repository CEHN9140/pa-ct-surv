import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]));sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from models import JointTeacher,gradient_cos


def test_independent_branches_zero_residual_and_calibration():
    torch.set_num_threads(1);ct=torch.randn(3,7);pa=torch.randn(3,25,1280);models=[]
    for residual in [False,True]:
        torch.manual_seed(123)
        model=JointTeacher(7,{str(i):[i] for i in range(7)},dropout=0.,residual=residual).eval()
        risk,rc,rp=model(ct,pa)
        torch.testing.assert_close(risk,(rc+rp)/2)
        # CT risk has no pathology dependence.
        torch.testing.assert_close(rc,model(ct,pa+10)[1])
        risk.sum().backward()
        assert model.pa_branch.mil.risk_head.weight.grad.abs().sum()>0
        assert model.ct_branch.risk_head[-1].weight.grad.abs().sum()>0
        if residual:assert model.delta[-1].weight.grad.abs().sum()>0
        models.append(model)
    for key,v in models[0].state_dict().items():torch.testing.assert_close(v,models[1].state_dict()[key])
    assert abs(gradient_cos([torch.tensor([1.,0.])],[torch.tensor([-1.,0.])])+1)<1e-7


def test_source_targets_only_training_and_unit_scale():
    from run import targets,COHORT
    from dataset import load_radiomics_cohort
    import numpy as np
    cohort=load_radiomics_cohort(COHORT)
    for source in ['ct','pa','average','cross']:
        values=targets(cohort,0,source)
        assert set(values)==set(cohort[cohort.split!=0].case_id)
        assert abs(np.mean(list(values.values())))<1e-8
        assert abs(np.std(list(values.values()))-1)<1e-8


def test_student_conflict_logging_keeps_updates(tmp_path):
    from run import student_train
    from ct_train import train_ct
    from model.radiomics import DeepSurv
    from types import SimpleNamespace
    x=torch.randn(4,7);e=torch.tensor([1,0,1,1]);t=torch.arange(1,5).float();batch=[(x,e,t,list('abcd'))];targets=dict(zip('abcd',[1.,0.,-1.,2.]))
    for mode in ['mse','listwise_kd']:
        models=[]
        for monitored in [False,True]:
            torch.manual_seed(123);model=DeepSurv(7,dropout=.25)
            folder=tmp_path/f'{mode}_{monitored}';folder.mkdir()
            args=SimpleNamespace(num_epochs=1,patience=0,distill_mode=mode,kd_temperature=8.,alpha_kd=10.)
            fn=student_train if monitored else train_ct
            fn(model,batch,batch,torch.optim.Adam(model.parameters(),lr=1e-4),args,torch.device('cpu'),0,folder,targets);models.append(model)
        for key,v in models[0].state_dict().items():torch.testing.assert_close(v,models[1].state_dict()[key])


def test_warm_branch_refit_uses_expected_parameter_shapes():
    from model.build import Pa_Model
    from model.radiomics import DeepSurv
    pa=Pa_Model('abmil',feature_dim=1280,abmil_dropout=.25,l2_normalize=False)
    ct=DeepSurv(7,dropout=.25)
    joint=JointTeacher(7,{str(i):[i] for i in range(7)})
    joint.pa_branch.load_state_dict(pa.state_dict(),strict=True)
    joint.ct_branch.load_state_dict(ct.state_dict(),strict=True)
    joint.eval();pa.eval();ct.eval()
    x=torch.randn(2,7);p=torch.randn(2,25,1280)
    out=joint(x,p)
    torch.testing.assert_close(out[1],ct(x));torch.testing.assert_close(out[2],pa(p)[0])
