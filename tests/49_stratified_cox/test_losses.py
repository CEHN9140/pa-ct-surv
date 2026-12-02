import unittest
import torch
from losses import stratified_cox
from loss import cox_loss
class StratifiedTest(unittest.TestCase):
 def test_single_stratum_and_separate_shifts(self):
  r=torch.tensor([.2,-.1,.4,.5],requires_grad=True);t=torch.tensor([1.,2.,2.,4.]);e=torch.tensor([1,0,1,0]);b=torch.tensor([0,0,1,1])
  torch.testing.assert_close(stratified_cox(r,t,e,torch.zeros_like(b)),cox_loss(r,t,e))
  z=stratified_cox(r,t,e,b);torch.testing.assert_close(z,stratified_cox(r+torch.tensor([5.,5.,-3.,-3.]),t,e,b))
  expected=(cox_loss(r[:2],t[:2],e[:2])+cox_loss(r[2:],t[2:],e[2:]))/2;torch.testing.assert_close(z,expected);z.backward();self.assertTrue(torch.isfinite(r.grad).all())
 def test_zero_events_and_singleton(self):
  r=torch.randn(3,requires_grad=True);t=torch.tensor([1.,2.,3.]);e=torch.zeros(3);b=torch.tensor([0,1,2]);z=stratified_cox(r,t,e,b);z.backward();self.assertEqual(float(z),0.);torch.testing.assert_close(r.grad,torch.zeros(3))
if __name__=='__main__':unittest.main()
