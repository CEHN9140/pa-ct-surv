"""Beta0 must preserve the original training trajectory despite extra monitoring."""
import tempfile,contextlib,io
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader,TensorDataset
from models import RepresentationTeacher
from trainer import train_pact as adapted
from pact_train import train_pact as original

def check(device):
    torch.set_num_threads(1);torch.manual_seed(89)
    ct=torch.randn(12,14);pa=torch.randn(12,25,1280)
    ev=torch.ones(12);tm=torch.arange(1,13).float();ids=torch.arange(12)
    ds=TensorDataset(ct,pa,ev,tm,ids);groups={str(i):[2*i,2*i+1] for i in range(7)}
    args=SimpleNamespace(num_epochs=2,cox_batch_size=4,survival_loss='cox',lambda_ct=0.,lambda_pa=0.,
                         alignment_weight=.1,rnc_weight=0.,patience=0)
    states=[]
    with tempfile.TemporaryDirectory() as td:
        for i,fn in enumerate((original,adapted)):
            torch.manual_seed(123);m=RepresentationTeacher(14,groups,4,.25).to(device)
            opt=torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=5e-4)
            tr=DataLoader(ds,batch_size=1,shuffle=True);va=DataLoader(ds,batch_size=4)
            path=Path(td)/str(i);path.mkdir();kwargs={'train_eval_loader':va} if i else {}
            with contextlib.redirect_stdout(io.StringIO()):
                fn(m,tr,va,opt,args,torch.device(device),0,path,**kwargs)
            states.append({k:v.clone() for k,v in m.state_dict().items()})
        for k,v in states[0].items():torch.testing.assert_close(v,states[1][k],atol=0,rtol=0)
    print('PASS beta0 two-epoch original/adapted selected checkpoint exact',device)
if __name__=='__main__':
    import sys
    check('cuda' if '--gpu' in sys.argv else 'cpu')
