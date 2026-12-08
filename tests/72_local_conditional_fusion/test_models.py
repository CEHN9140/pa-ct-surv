import argparse,torch
from models import LocalConditionalTeacher,TokenConcatMaxPAMT

def check(device):
    torch.set_num_threads(1);groups={str(i):[i*2,i*2+1] for i in range(7)}
    models=[]
    for mode in ('baseline','additive','multiplicative'):
        torch.manual_seed(123);m=LocalConditionalTeacher(14,groups,4,mode,16,.25).to(device)
        models.append(m)
    a,b,c=models
    assert sum(p.numel() for p in b.parameters())==sum(p.numel() for p in c.parameters())
    assert sum(p.numel() for p in b.parameters())-sum(p.numel() for p in a.parameters())==12288
    for k,v in a.state_dict().items():
        torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0);torch.testing.assert_close(v,c.state_dict()[k],atol=0,rtol=0)
    for k,v in b.state_dict().items():torch.testing.assert_close(v,c.state_dict()[k],atol=0,rtol=0)
    torch.manual_seed(123);orig=TokenConcatMaxPAMT(14,groups,4,.25).to(device)
    ct=torch.randn(3,14,device=device);pa=torch.randn(3,25,1280,device=device)
    for training in (False,True):
        results=[]
        for m in [orig,*models]:
            m.train(training);torch.manual_seed(98);out=m(ct,pa)
            results.append((out,torch.random.get_rng_state(),torch.cuda.get_rng_state() if device=='cuda' else None))
        ref=results[0]
        for out,rng,gpu in results[1:]:
            for idx in (0,3):torch.testing.assert_close(ref[0][idx],out[idx],atol=0,rtol=0)
            assert torch.equal(ref[1],rng)
            if gpu is not None:assert torch.equal(ref[2],gpu)
    for m in (b,c):
        m.eval();opt=torch.optim.SGD(m.parameters(),lr=.001)
        for step in range(2):
            opt.zero_grad();out=m(ct,pa);(out[0].square().sum()+.1*out[3]).backward()
            assert m.wo.weight.grad.norm()>0
            if step:
                for p in (m.up.weight,m.uc.weight):assert p.grad.norm()>0 and torch.isfinite(p.grad).all()
            opt.step()
        q=torch.randn(2,25,256,device=device);h=torch.randn_like(q)
        actual=m.local_delta(q,h)
        expected=m.wo(m.up(q)+m.uc(h) if m.mode=='additive' else m.up(q)*m.uc(h))
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    return dict(passed=True,device=device,added_parameters=12288,matched_shared_initialization=True,
                initial_original_forward_and_rng_exact=True,additive_product_formulas_verified=True,
                gradients_verified_after_zero_output_initialization=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--gpu',action='store_true');args=ap.parse_args()
    result=check('cuda' if args.gpu else 'cpu')
    if args.gpu:
        from protocol import dump,HERE
        result['gpu']=torch.cuda.get_device_name();dump(HERE/'gpu_preflight.json',result)
    print(result)
