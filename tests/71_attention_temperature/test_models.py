import argparse,sys
import torch
from torch.nn import functional as F
from models import TemperatureAttention,TemperatureTeacher,TokenConcatMaxPAMT

def check(device):
    torch.manual_seed(123)
    original=torch.nn.MultiheadAttention(256,1,dropout=.25,batch_first=True).to(device)
    replacement=TemperatureAttention(256,1,dropout=.25,batch_first=True).to(device)
    replacement.load_state_dict(original.state_dict());replacement.temperature=1.
    q=torch.randn(3,25,256,device=device,requires_grad=True);c=torch.randn(3,7,256,device=device,requires_grad=True)
    for training in (False,True):
        original.train(training);replacement.train(training)
        torch.manual_seed(9);a=original(q,c,c,need_weights=False)[0]
        cpu=torch.random.get_rng_state();gpu=torch.cuda.get_rng_state() if device=='cuda' else None
        torch.manual_seed(9);b=replacement(q,c,c,need_weights=False)[0]
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        assert torch.equal(cpu,torch.random.get_rng_state())
        if gpu is not None:assert torch.equal(gpu,torch.cuda.get_rng_state())
    replacement.eval();entropies=[]
    for tau in (1.,1./16,1./64):
        replacement.temperature=tau
        qi=F.linear(q,replacement.in_proj_weight[:256],replacement.in_proj_bias[:256])
        ki=F.linear(c,replacement.in_proj_weight[256:512],replacement.in_proj_bias[256:512])
        vi=F.linear(c,replacement.in_proj_weight[512:],replacement.in_proj_bias[512:])
        a=(qi@ki.transpose(-2,-1)/(16*tau)).softmax(-1)
        expected=replacement.out_proj(a@vi)
        actual=replacement(q,c,c,need_weights=False)[0]
        # Sharper logits amplify float32 reduction-order differences between explicit
        # matmul/softmax and fused SDPA; check an independent float64 reference.
        ad=(qi.double()@ki.double().transpose(-2,-1)/(16*tau)).softmax(-1)
        exact=F.linear(ad@vi.double(),replacement.out_proj.weight.double(),replacement.out_proj.bias.double())
        torch.testing.assert_close(exact,actual.double(),atol=1e-5,rtol=1e-5)
        entropies.append(float(-(a*a.clamp_min(1e-30).log()).sum(-1).mean()))
        replacement.zero_grad();actual.square().sum().backward()
        for part in replacement.in_proj_weight.grad.chunk(3):assert part.norm()>0 and torch.isfinite(part).all()
    assert entropies[0]>entropies[1]>entropies[2]
    groups={str(i):[2*i,2*i+1] for i in range(7)}
    torch.manual_seed(123);base=TokenConcatMaxPAMT(14,groups,4,.25).to(device).eval();rng=torch.random.get_rng_state()
    torch.manual_seed(123);m=TemperatureTeacher(14,groups,4,1.,.25).to(device).eval()
    assert torch.equal(rng,torch.random.get_rng_state())
    for k,v in base.state_dict().items():torch.testing.assert_close(v,m.state_dict()[k],atol=0,rtol=0)
    ct=torch.randn(3,14,device=device);pa=torch.randn(3,25,1280,device=device)
    ref=base(ct,pa);out=m(ct,pa)
    torch.testing.assert_close(out[0],ref[0],atol=0,rtol=0)
    for tau in (1.,1./16,1./64):
        m.coattn.temperature=tau
        torch.testing.assert_close(m(ct,pa)[3],ref[3],atol=0,rtol=0)
    return entropies

if __name__=='__main__':
    torch.set_num_threads(1);a=argparse.ArgumentParser();a.add_argument('--gpu',action='store_true');opts=a.parse_args()
    device='cuda' if opts.gpu else 'cpu'
    ent=check(device)
    if opts.gpu:
        from protocol import dump,HERE
        dump(HERE/'gpu_preflight.json',dict(passed=True,device=device,gpu=torch.cuda.get_device_name(),tau1_exact_original_forward_and_rng=True,temperature_matches_explicit_formula=True,qkv_gradients_preserved=True,pamt_unchanged=True,entropy_example=ent))
    print('PASS',device,'forward, RNG, temperature formula, gradients, shared initialization, unchanged PAMT')
