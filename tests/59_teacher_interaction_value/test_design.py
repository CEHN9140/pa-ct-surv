import unittest
import torch
from protocol import ROOT
from network import InteractionTeacher


class DesignTest(unittest.TestCase):
    def model(self,v):
        torch.manual_seed(123)
        return InteractionTeacher(14,v).eval()

    def test_common_initialization_and_rng(self):
        a=self.model('additive');state=torch.get_rng_state()
        b=self.model('interaction');torch.testing.assert_close(state,torch.get_rng_state(),rtol=0,atol=0)
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)

    def test_exact_decomposition(self):
        ct=torch.randn(3,14);pa=torch.randn(3,25,1280)
        for v in ['additive','interaction']:
            m=self.model(v);rp,rc,ri=m.components(ct,pa)
            torch.testing.assert_close(m(ct,pa)[0],rp+rc+(ri if v=='interaction' else 0))
        a,b=self.model('additive'),self.model('interaction')
        torch.testing.assert_close(b(ct,pa)[0]-a(ct,pa)[0],b.components(ct,pa)[2],atol=1e-6,rtol=1e-5)

    def test_joint_gradients(self):
        for v in ['additive','interaction']:
            m=self.model(v);ct=torch.randn(2,14,requires_grad=True);pa=torch.randn(2,25,1280,requires_grad=True)
            m(ct,pa)[0].sum().backward()
            self.assertGreater(ct.grad.norm().item(),0);self.assertGreater(pa.grad.norm().item(),0)
            for factor in [m.pa_factor,m.ct_factor]:
                if v=='interaction':self.assertGreater(factor.weight.grad.norm().item(),0)
                else:self.assertIsNone(factor.weight.grad)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
