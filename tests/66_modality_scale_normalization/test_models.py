import unittest
import torch
from protocol import SETTINGS
from models import NormalizedTeacher,FusionPoolingTeacher,drain_stats


class NormalizationTests(unittest.TestCase):
    def test_weights_axes_response_and_gradients(self):
        torch.set_num_threads(1);groups={str(i):[2*i,2*i+1] for i in range(7)}
        torch.manual_seed(123);base=FusionPoolingTeacher(14,groups,'token_concat','max',dropout=.25).eval()
        rng=torch.random.get_rng_state();ct=torch.randn(3,14);pa=torch.randn(3,25,1280)
        ref=base(ct,pa)[0]
        for arm,(a,b) in SETTINGS.items():
            torch.manual_seed(123);m=NormalizedTeacher(14,groups,a,b,dropout=.25).eval()
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertEqual(set(base.state_dict()),set(m.state_dict()))
            for k,v in base.state_dict().items():torch.testing.assert_close(v,m.state_dict()[k],atol=0,rtol=0)
            x=ct.clone().requires_grad_();y=pa.clone().requires_grad_()
            m.collect=True;r=m(x,y)[0];stats=drain_stats(m)
            self.assertEqual(stats['patients'],3)
            if arm=='A':torch.testing.assert_close(r,ref,atol=0,rtol=0)
            # With eps1e-5, LN norms depend on variance and need not equal sqrt(256).
            with torch.no_grad():
                q=m.pa_projection(m.pa_branch.compression(y))
                c=torch.stack([e(x[:,idx]) for e,idx in zip(m.ct_encoders,groups.values())],dim=1)
                h=m.coattn(m.norm(q) if a else q,m.norm(c) if a else c,
                           m.norm(c) if a else c,need_weights=False)[0]
            def expected_ln_norm(t):
                var=t.var(dim=-1,unbiased=False)
                return float((256*var/(var+1e-5)).sqrt().mean())
            if a:
                self.assertAlmostEqual(stats['q_attention'],expected_ln_norm(q),places=4)
                self.assertAlmostEqual(stats['ct_attention'],expected_ln_norm(c),places=4)
            if b:
                self.assertAlmostEqual(stats['q_concat'],expected_ln_norm(q),places=4)
                self.assertAlmostEqual(stats['h_concat'],expected_ln_norm(h),places=4)
            r.square().sum().backward()
            for grad in (x.grad,y.grad):self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad.norm()),0)
            for mask in ('ct_input','pa_input','direct_pa','guided_ct'):
                m.mask=mask
                with torch.no_grad():self.assertTrue(torch.isfinite(m(ct,pa)[0]).all())

    def test_diagnostics_do_not_change_risks_or_rng(self):
        torch.manual_seed(1);m=NormalizedTeacher(14,{str(i):[2*i,2*i+1] for i in range(7)},True,True).eval()
        x=torch.randn(2,14);y=torch.randn(2,25,1280)
        r=m(x,y)[0];rng=torch.random.get_rng_state();m.collect=True
        torch.testing.assert_close(r,m(x,y)[0],atol=0,rtol=0)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))


if __name__=='__main__':unittest.main()
