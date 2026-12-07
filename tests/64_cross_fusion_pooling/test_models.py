import unittest
import torch
from protocol import FUSIONS,POOLS
from models import FusionPoolingTeacher,TokenPool


class FusionTests(unittest.TestCase):
    def test_pool_axes(self):
        x=torch.arange(2*25*256,dtype=torch.float32).reshape(2,25,256)
        torch.testing.assert_close(TokenPool('mean')(x),x.mean(1))
        torch.testing.assert_close(TokenPool('max')(x),x.max(1).values)
        a=TokenPool('abmil',0)
        for p in a.score.parameters(): torch.nn.init.zeros_(p)
        torch.testing.assert_close(a(x),x.mean(1),atol=.002,rtol=1e-6)

    def test_nine_arms_shared_weights_gradients_and_order(self):
        torch.set_num_threads(1)
        shared=None; rng=None
        for fusion in FUSIONS:
            for pool in POOLS:
                torch.manual_seed(123)
                m=FusionPoolingTeacher(14,{str(i):[2*i,2*i+1] for i in range(7)},fusion,pool,dropout=.25).eval()
                weights={k:v for k,v in m.state_dict().items() if k.startswith(
                    ('pa_branch.','pa_projection.','ct_encoders.','coattn.'))}
                if shared is None: shared=weights; rng=torch.random.get_rng_state()
                else:
                    for k in shared: torch.testing.assert_close(shared[k],weights[k],rtol=0,atol=0)
                    self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
                ct=torch.randn(3,14,requires_grad=True);pa=torch.randn(3,25,1280,requires_grad=True)
                risk=m(ct,pa)[0];perm=torch.randperm(25)
                torch.testing.assert_close(risk,m(ct,pa[:,perm])[0],atol=2e-6,rtol=2e-5)
                dense=[l for l in m.risk_head if isinstance(l,torch.nn.Linear)]
                dims=[dense[0].in_features]+[l.out_features for l in dense]
                self.assertEqual(dims,[512,256,128,1] if fusion=='separate' else [256,128,1])
                self.assertEqual(sum(isinstance(l,torch.nn.LayerNorm) for l in m.risk_head),len(dense)-1)
                risk.square().sum().backward()
                for g in (ct.grad,pa.grad,m.coattn.in_proj_weight.grad):
                    self.assertTrue(torch.isfinite(g).all());self.assertGreater(float(g.norm()),0)


if __name__=='__main__': unittest.main()
