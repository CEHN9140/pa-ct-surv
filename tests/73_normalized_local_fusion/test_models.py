import argparse,torch
from torch.nn import functional as F
from models import NormalizedLocalTeacher,TokenConcatMaxPAMT

def check(device):
    torch.set_num_threads(1);groups={str(i):[i*2,i*2+1] for i in range(7)};models=[];rngs=[]
    for mode in ('baseline','additive','multiplicative'):
        torch.manual_seed(123);m=NormalizedLocalTeacher(14,groups,4,mode,16,.25).to(device)
        models.append(m);rngs.append(torch.random.get_rng_state())
    a,b,c=models
    assert all(torch.equal(rngs[0],r) for r in rngs)
    assert sum(p.numel() for p in b.parameters())==sum(p.numel() for p in c.parameters())
    assert sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters())==12288
    for k,v in a.state_dict().items():
        torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0);torch.testing.assert_close(v,c.state_dict()[k],atol=0,rtol=0)
    for k,v in b.state_dict().items():torch.testing.assert_close(v,c.state_dict()[k],atol=0,rtol=0)
    assert (b.wo.weight!=0).all() and .0008<float(b.wo.weight.std())<.0012
    torch.manual_seed(123);orig=TokenConcatMaxPAMT(14,groups,4,.25).to(device)
    ct=torch.randn(3,14,device=device);pa=torch.randn(3,25,1280,device=device)
    for training in (False,True):
        outs=[]
        for m in (orig,a,b,c):
            m.train(training);torch.manual_seed(98);out=m(ct,pa)
            outs.append((out,torch.random.get_rng_state(),torch.cuda.get_rng_state() if device=='cuda' else None))
        torch.testing.assert_close(outs[0][0][0],outs[1][0][0],atol=0,rtol=0)
        for out,rng,gpu in outs[1:]:
            torch.testing.assert_close(outs[0][0][3],out[3],atol=0,rtol=0)
            assert torch.equal(outs[0][1],rng)
            if gpu is not None:assert torch.equal(outs[0][2],gpu)
    for m in (b,c):
        m.eval();m.zero_grad();out=m(ct,pa);out[0].square().sum().backward()
        for p in (m.up.weight,m.uc.weight,m.wo.weight):assert p.grad.norm()>0 and torch.isfinite(p.grad).all()
        q=torch.randn(2,25,256,device=device);h=torch.randn_like(q)
        p=F.layer_norm(m.up(q),(16,),eps=1e-5);r=F.layer_norm(m.uc(h),(16,),eps=1e-5)
        expected=m.wo(p+r if m.mode=='additive' else p*r)
        torch.testing.assert_close(m.local_delta(q,h),expected,atol=0,rtol=0)
        assert m.local_delta(q,h).norm()>0
    # Logging optimizer must not change the update it observes.
    from gradient_logging import LoggingAdam
    torch.manual_seed(123);ref=NormalizedLocalTeacher(14,groups,4,'multiplicative',16,.25).to(device).eval()
    ref.load_state_dict(c.state_dict());c.zero_grad();ref.zero_grad()
    standard=torch.optim.Adam(ref.parameters(),lr=1e-4,weight_decay=5e-4)
    logged=LoggingAdam(c,lr=1e-4,weight_decay=5e-4)
    for m in (ref,c):m(ct,pa)[0].square().sum().backward()
    standard.step();logged.step()
    for k,v in ref.state_dict().items():torch.testing.assert_close(v,c.state_dict()[k],atol=0,rtol=0)
    return dict(passed=True,device=device,added_parameters=12288,shared_initialization_and_rng_matched=True,
      unchanged_original_path_and_pamt=True,nonzero_initial_wo=True,first_step_up_uc_wo_gradients=True,
      normalized_addition_product_verified=True,logged_adam_update_exact=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',action='store_true');args=ap.parse_args()
    result=check('cuda' if args.gpu else 'cpu')
    if args.gpu:
        from protocol import dump,HERE
        result['gpu']=torch.cuda.get_device_name();dump(HERE/'gpu_preflight.json',result)
    print(result)
