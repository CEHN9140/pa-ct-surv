import argparse,torch,tempfile,contextlib,io
from pathlib import Path
from types import SimpleNamespace
from torch.utils.data import DataLoader,TensorDataset
from models import MultiViewTeacher,TokenConcatMaxPAMT,sample_subbag
from objective import multiview_loss
from loss.survival_loss import cox_loss
from trainer import train_pact

def check(device):
    torch.set_num_threads(1);groups={str(i):[i*2,i*2+1] for i in range(7)}
    torch.manual_seed(123);base=TokenConcatMaxPAMT(14,groups,4,.25).to(device)
    rng=torch.random.get_rng_state()
    torch.manual_seed(123);m=MultiViewTeacher(14,groups,4,.25).to(device)
    assert torch.equal(rng,torch.random.get_rng_state())
    for k,v in base.state_dict().items():torch.testing.assert_close(v,m.state_dict()[k],atol=0,rtol=0)
    ct=torch.randn(4,14,device=device);pa=torch.randn(4,25,1280,device=device)
    gen=torch.Generator().manual_seed(456);cpu=torch.random.get_rng_state()
    sub,idx=sample_subbag(pa,gen)
    assert torch.equal(cpu,torch.random.get_rng_state()) and sub.shape==(4,20,1280)
    assert all(len(row.unique())==20 and bool((row[1:]>row[:-1]).all()) for row in idx)
    torch.testing.assert_close(sub,torch.stack([p[j] for p,j in zip(pa,idx)]),atol=0,rtol=0)
    gen2=torch.Generator().manual_seed(456);s2,i2=sample_subbag(pa,gen2)
    torch.testing.assert_close(sub,s2,atol=0,rtol=0);assert torch.equal(idx,i2)
    for training in (False,True):
        base.train(training);m.train(training);torch.manual_seed(98);ref=base(ct,pa)
        cpu=torch.random.get_rng_state();gpu=torch.cuda.get_rng_state() if device=='cuda' else None
        torch.manual_seed(98);got=m(ct,pa)
        for k in (0,3):torch.testing.assert_close(got[k],ref[k],atol=0,rtol=0)
        assert torch.equal(cpu,torch.random.get_rng_state())
        if gpu is not None:assert torch.equal(gpu,torch.cuda.get_rng_state())
    m.eval();m.zero_grad();out=m(ct,sub);(out[0].square().mean()+.1*out[-1]).backward()
    for p in (m.pa_projection[0].weight,m.ct_encoders[0][0].weight):assert torch.isfinite(p.grad).all() and p.grad.norm()>0
    r=torch.tensor([.5,-.2,.1,1.],device=device,requires_grad=True)
    s=torch.tensor([.1,.3,-.4,.2],device=device,requires_grad=True)
    t=torch.tensor([1.,2.,3.,4.],device=device);e=torch.tensor([1.,0.,1.,0.],device=device)
    af,am=torch.tensor(1.,device=device),torch.tensor(2.,device=device)
    loss,p=multiview_loss(r,s,t,e,af,am,1.)
    expected=.5*(cox_loss(r,t,e)+cox_loss(s,t,e))+.1*(af+am)/2+(r-s).square().mean()
    torch.testing.assert_close(loss,expected,atol=0,rtol=0)
    gr,gs=torch.autograd.grad(p['consistency'],(r,s))
    torch.testing.assert_close(gr,2*(r-s)/len(r));torch.testing.assert_close(gs,-gr)
    same,parts=multiview_loss(r,r,t,e,af,af,1.)
    torch.testing.assert_close(same,cox_loss(r,t,e)+.1*af,atol=0,rtol=0);assert parts['consistency']==0
    # Two actual trainer updates: guard accumulation and full-view-only validation.
    calls={'train':[],'eval':[]}
    def hook(mod,args,output):calls['train' if mod.training else 'eval'].append(args[1].shape[1])
    handle=m.register_forward_hook(hook)
    ds=TensorDataset(torch.randn(8,14),torch.randn(8,25,1280),torch.ones(8),torch.arange(1,9).float(),torch.arange(8))
    opts=SimpleNamespace(seed=123,cox_batch_size=4,num_epochs=1,patience=0,consistency_weight=1.)
    with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
        opt=torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=5e-4)
        train_pact(m,DataLoader(ds,batch_size=1),DataLoader(ds,batch_size=4),opt,opts,torch.device(device),0,Path(td))
    handle.remove();assert calls['train']==[25,20]*8 and calls['eval']==[25,25]
    return dict(passed=True,device=device,parameter_and_full_forward_rng_match=True,
        without_replacement_original_order_verified=True,independent_mask_rng=True,
        separate_risk_set_loss_verified=True,consistency_gradients_both_views=True,
        subbag_gradients_both_encoders=True,two_view_training_and_full_validation_verified=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',action='store_true');args=ap.parse_args();result=check('cuda' if args.gpu else 'cpu')
    if args.gpu:
        from protocol import HERE,dump
        result['gpu']=torch.cuda.get_device_name();dump(HERE/'gpu_preflight.json',result)
    print(result)
