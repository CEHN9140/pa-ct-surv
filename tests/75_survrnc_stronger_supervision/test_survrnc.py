import argparse,importlib.util
from pathlib import Path
import numpy as np,torch
from survrnc import SurvRNCLoss,official_relation_codes,relation_weights
from models import RepresentationTeacher,TokenConcatMaxPAMT

def slow_loss(z,t,e):
    if int(e.sum())<3:return z.sum()*0
    weights=relation_weights(t,e);n=len(t);sim=-torch.linalg.vector_norm(z[:,None]-z[None,:],dim=-1)/2
    terms=[]
    for a in range(n):
        for p in range(n):
            if p==a:continue
            denominator=[sim[a,p]]
            for k in range(n):
                if k in (a,p) or weights[a,p,k]==0:continue
                denominator.append(sim[a,k]+weights[a,p,k].log())
            terms.append(torch.logsumexp(torch.stack(denominator),0)-sim[a,p])
    return torch.stack(terms).mean()

def official_reference_codes(t,e):
    spec=importlib.util.spec_from_file_location('official74',Path(__file__).parent/'vendor/rnc_loss_official.py')
    official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
    n=len(t);delta=t[None,:]-t[:,None];out=torch.zeros(n,n,n,dtype=torch.long)
    for a in range(n):
        d=delta[a];base=d.expand(n,n);regions=base.clone()
        regions[d==0]=0;regions[base>d.abs()[:,None]]=3
        regions[(base.abs()<=d.abs()[:,None])&(base.abs()>0)]=2
        regions[-base>d.abs()[:,None]]=1;regions.fill_diagonal_(0)
        raw=(e*10+regions)*(regions!=0)
        keep=[i for i in range(n) if i!=a]
        mapped=official._func(((e+10*e[a])*d.sign())[keep].numpy(),raw[keep][:,keep].numpy())
        for j,p in enumerate(keep):out[a,p,keep]=torch.from_numpy(mapped[j]).long()
    return out

def check(device):
    torch.set_num_threads(1);torch.manual_seed(7)
    # Exercise every official anchor/positive censoring case, with ties as well.
    t=torch.tensor([6.,8.,24.,48.,7.,8.,4.]);e=torch.tensor([1.,1.,1.,0.,0.,0.,1.])
    torch.testing.assert_close(official_relation_codes(t,e),official_reference_codes(t,e),atol=0,rtol=0)
    z=torch.randn(len(t),9,dtype=torch.double,device=device,requires_grad=True);t=t.to(device,dtype=torch.double);e=e.to(device)
    fn=SurvRNCLoss();loss=fn(z,t,e);slow=slow_loss(z,t,e)
    torch.testing.assert_close(loss,slow,atol=1e-12,rtol=1e-12)
    g=torch.autograd.grad(loss,z,retain_graph=True)[0];gs=torch.autograd.grad(slow,z)[0]
    torch.testing.assert_close(g,gs,atol=1e-11,rtol=1e-11)
    assert torch.isfinite(g).all() and g.norm()>0 and loss>=0
    perm=torch.randperm(len(t),device=device)
    torch.testing.assert_close(fn(z[perm],t[perm],e[perm]),loss,atol=1e-12,rtol=1e-12)
    # Fully observed case must reduce to one-view ordinary RNC including distance ties.
    ea=torch.ones_like(e);dt=(t[:,None]-t[None,:]).abs();sim=-torch.cdist(z,z)/2;parts=[]
    for a in range(len(t)):
        for p in range(len(t)):
            if a==p:continue
            keep=(dt[a]>=dt[a,p]);keep[a]=False
            parts.append(torch.logsumexp(sim[a,keep],0)-sim[a,p])
    torch.testing.assert_close(fn(z,t,ea),torch.stack(parts).mean(),atol=1e-12,rtol=1e-12)
    for es in [torch.zeros_like(e),torch.tensor([1.,0,0,0,0,0,0],device=device)]:
        v=fn(z,t,es);assert float(v)==0
        gg=torch.autograd.grad(v,z,retain_graph=True)[0];assert torch.isfinite(gg).all()
    assert float(fn(z[:2],t[:2],e[:2]))==0
    same=fn(z,torch.ones_like(t),ea);assert torch.isfinite(same)
    # Known user example: A6event/B8event, C24event & D48censor known farther; E7censor uncertain.
    w=relation_weights(t,e)
    assert float(w[0,1,2])==1 and float(w[0,1,3])==1 and float(w[0,1,4])==.5
    # Monotone time-unit changes retain ordinal relations, not feature rescaling.
    torch.testing.assert_close(fn(z,t*30+10,e),loss,atol=1e-12,rtol=1e-12)
    groups={str(i):[i*2,i*2+1] for i in range(7)}
    torch.manual_seed(123);base=TokenConcatMaxPAMT(14,groups,4,.25).to(device)
    torch.manual_seed(123);m=RepresentationTeacher(14,groups,4,.25).to(device)
    assert sum(p.numel() for p in base.parameters())==sum(p.numel() for p in m.parameters())
    for k,v in base.state_dict().items():torch.testing.assert_close(v,m.state_dict()[k],atol=0,rtol=0)
    ct=torch.randn(6,14,device=device);pa=torch.randn(6,25,1280,device=device)
    for training in (False,True):
        base.train(training);m.train(training);torch.manual_seed(31);out=base(ct,pa)
        cpu=torch.random.get_rng_state();gpu=torch.cuda.get_rng_state() if device=='cuda' else None
        torch.manual_seed(31);got=m(ct,pa)
        torch.testing.assert_close(out[0],got[0],atol=0,rtol=0);torch.testing.assert_close(out[3],got[-1],atol=0,rtol=0)
        assert got[3].shape==(6,256) and got[3].requires_grad
        assert torch.equal(cpu,torch.random.get_rng_state())
        if gpu is not None:assert torch.equal(gpu,torch.cuda.get_rng_state())
    m.eval();m.zero_grad();out=m(ct,pa)
    fn(out[3],torch.arange(6,device=device).float(),torch.ones(6,device=device)).backward()
    assert m.pa_projection[0].weight.grad.norm()>0 and m.ct_encoders[0][0].weight.grad.norm()>0
    assert all(p.grad is None for p in m.risk_head.parameters())
    return dict(passed=True,device=device,official_censor_table_exact=True,paper_denominator_scalar_and_gradient_verified=True,
      uncensored_RNC_reduction_including_ties=True,permutation_invariant=True,low_event_and_tiny_batch_safe=True,
      original_forward_rng_parameters_unchanged=True,feature_gradients_reach_both_encoders=True,no_risk_head_rnc_gradient=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');args=p.parse_args()
    result=check('cuda' if args.gpu else 'cpu')
    if args.gpu:
        from protocol import dump,HERE
        result['gpu']=torch.cuda.get_device_name();dump(HERE/'gpu_preflight.json',result)
    print(result)
