import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from common import pairs,calibrate
from crossfit import inner_splits


def test_inner_held_labels_do_not_enter_fit_or_stop():
    cohort=pd.DataFrame(dict(event=[0,1]*36));outer=np.arange(60)
    seen=[]
    for k,complement,held,fit,stop in inner_splits(cohort,outer):
        assert not set(held)&(set(fit)|set(stop))
        assert set(complement)==set(fit)|set(stop)
        assert not set(range(60,72))&(set(held)|set(complement))
        seen.extend(held)
    assert sorted(seen)==list(outer)


def test_pair_transitions_and_calibration():
    from pair_audit import transition
    t=np.array([1.,2.,3.,4.]);e=np.array([1,1,0,1])
    rows=transition([4,3,2,1],[1,2,3,4],t,e)
    assert rows[0]['destroyed']==rows[0]['n_pairs'] and rows[0]['corrected']==0
    a,mu,sd=calibrate([3.,5.],[1.,3.,5.]);np.testing.assert_allclose(a,[0,2/sd])


def test_teacher_refit_and_prediction_cpu():
    import torch
    from common import PaData,train_teacher,predict
    from model.radiomics import RadiomicsTeacher
    torch.set_num_threads(1)
    cohort=pd.DataFrame(dict(case_id=list('abcdef'),event=[1,0,1,0,1,0],time=[1.,2.,3.,4.,5.,6.]))
    features=pd.DataFrame(np.random.default_rng(1).normal(size=(6,7)))
    bags=[torch.randn(25,1280) for _ in range(6)]
    data=PaData(cohort,features,[0,1,2,3],bags)
    model=RadiomicsTeacher(7,fusion_type='crossattention',alignment_topk=2,feature_groups={str(i):[i] for i in range(7)})
    before=model.pa_branch.compression[0].weight.detach().clone()
    train_teacher(model,data,[0,1,2,3],torch.device('cpu'),1)
    assert not torch.equal(before,model.pa_branch.compression[0].weight)
    r=predict(model,data,[4,5],torch.device('cpu'));assert r.shape==(2,) and np.isfinite(r).all()
