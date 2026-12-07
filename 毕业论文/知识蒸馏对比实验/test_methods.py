import unittest
from protocol import ROOT
import torch
from network import Student
from objectives import relational_kd,fit_baseline,log_bins,probability_kl


class MethodTest(unittest.TestCase):
    def test_common_backbone_initialization_and_rng(self):
        states=[];rngs=[]
        for method in ['no_kd','mse','fitnet','rkd','probability_kl','listwise_kl']:
            torch.manual_seed(123);model=Student(method);states.append(model.state_dict());rngs.append(torch.get_rng_state())
        for state,rng in zip(states,rngs):
            for key,value in states[0].items():torch.testing.assert_close(value,state[key],atol=0,rtol=0)
            torch.testing.assert_close(rng,rngs[0],atol=0,rtol=0)

    def test_relations_and_teacher_detach(self):
        t=torch.randn(5,7,requires_grad=True);s=t.detach().clone().requires_grad_(True)
        loss=relational_kd(s,t);self.assertLess(loss.item(),1e-7);loss.backward();self.assertIsNone(t.grad)
        z=torch.zeros(4,5,requires_grad=True);loss=relational_kd(z,torch.zeros(4,8));loss.backward();self.assertTrue(torch.isfinite(z.grad).all())

    def test_probability_and_gradient(self):
        import numpy as np
        base=fit_baseline(np.array([0.,.5,-.5]),np.array([12.,36.,72.]),np.array([1,1,0]))
        r=torch.tensor([0.,1.],requires_grad=True);p=log_bins(r,base)
        torch.testing.assert_close(p.exp().sum(1),torch.ones(2,dtype=torch.float64))
        target=p.detach().clone();loss=probability_kl(log_bins(r+.2,base),target);loss.backward();self.assertTrue(torch.isfinite(r.grad).all())


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
