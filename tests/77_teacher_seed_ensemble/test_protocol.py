import tempfile,contextlib,io,argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,TensorDataset
from sksurv.metrics import concordance_index_censored
from models import Teacher
from trainer import select_epochs,refit_fixed_epochs,state_digest
from protocol import partition,roles_info,SEEDS
from analysis import calibrate,pairs,credit,pair_analysis
from pact_train import train_pact

def check(device):
    torch.set_num_threads(1)
    c=pd.DataFrame(dict(split=np.arange(50)%5,event=(np.arange(50)%3==0).astype(int)))
    role=roles_info(c,0)
    for seed in SEEDS:
        torch.manual_seed(seed);fit,stop,tr,va=partition(c,0)
        assert roles_info(c,0)==role and not set(fit)&set(va) and not set(stop)&set(va)
    train=np.array([[1.,2.,4.,8.],[-3.,0.,1.,2.],[4.,1.,3.,2.]])
    val=np.array([[2.,5.,1.,4.],[0.,3.,2.,1.],[8.,9.,2.,1.]])
    et,ev,mu,sd=calibrate(train,val);_,_,mu2,sd2=calibrate(train,val*100+7)
    np.testing.assert_array_equal(mu,mu2);np.testing.assert_array_equal(sd,sd2)
    np.testing.assert_allclose(ev,((val-train.mean(1)[:,None])/train.std(1)[:,None]).mean(0))
    t=np.array([1,2,2,4.]);e=np.array([1,1,0,0],bool);i,j=pairs(t,e)
    assert set(zip(i,j))=={(0,1),(0,2),(0,3),(1,2),(1,3)}
    risk=np.array([[3.,3.,2.,1.],[4.,3.,2.,1.],[4.,1.,3.,2.]])
    for r in risk:
        expected=concordance_index_censored(e,t,r)[0]
        assert abs(credit(r,i,j).mean()-expected)<1e-12
    result=pair_analysis(t,e,risk,risk.mean(0),['123','42','7'])
    cats=[r for r in result[1] if r['group']=='overall' and r['category'].endswith('_correct')]
    assert sum(r['count'] for r in cats)==4 # one pair has a member risk tie
    assert [r for r in result[1] if r['group']=='overall' and r['category']=='any_risk_tie'][0]['count']==1
    assert len(result[0])==9 and len(result[2])==9
    # Original learning/selection must be unchanged when using the same roles/seed.
    torch.manual_seed(91)
    ds=TensorDataset(torch.randn(8,14),torch.randn(8,25,1280),torch.ones(8),torch.arange(1,9).float(),torch.arange(8))
    groups={str(k):[2*k,2*k+1] for k in range(7)}
    args=SimpleNamespace(num_epochs=2,cox_batch_size=32,survival_loss='cox',lambda_ct=0.,lambda_pa=0.,alignment_weight=.1,patience=0)
    states=[];initials=[]
    with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
        for mode in (0,1):
            torch.manual_seed(123);model=Teacher(14,groups,4,.25).to(device)
            opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
            loader=DataLoader(ds,batch_size=1,shuffle=True);held=DataLoader(ds,batch_size=4)
            ck=Path(td)/str(mode);ck.mkdir();initials.append(state_digest(model))
            if mode==0:train_pact(model,loader,held,opt,args,torch.device(device),0,ck)
            else:selection=select_epochs(model,loader,held,opt,torch.device(device),ck,2,0)
            states.append({k:v.clone() for k,v in model.state_dict().items()})
        for k,v in states[0].items():torch.testing.assert_close(v,states[1][k],atol=0,rtol=0)
        torch.manual_seed(123);model=Teacher(14,groups,4,.25).to(device);assert state_digest(model)==initials[0]
        opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4);ck=Path(td)/'refit';ck.mkdir()
        calls=[];handle=model.register_forward_hook(lambda mod,args,out:calls.append(mod.training))
        refit_fixed_epochs(model,DataLoader(ds,batch_size=1),opt,torch.device(device),ck,2)
        handle.remove();assert calls==[True]*16 and len(pd.read_csv(ck/'epoch_refit.csv'))==2
    return dict(passed=True,device=device,roles_seed_independent=True,no_role_overlap=True,
        train_only_calibration_verified=True,pair_definition_and_risk_ties_verified=True,
        original_training_selection_two_epoch_exact=True,fresh_refit_same_initialization=True,
        fixed_epoch_refit_no_validation_calls=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');a=p.parse_args();r=check('cuda' if a.gpu else 'cpu')
    if a.gpu:
        from protocol import dump,HERE
        r['gpu']=torch.cuda.get_device_name();dump(HERE/'gpu_preflight.json',r)
    print(r)
