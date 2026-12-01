import unittest
import numpy as np
import torch
from networks import PrototypeRisk,increment_model,offset_risk
from support import summarize_bag,crossfit_parts,pair_metrics
class StudiesTest(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(123)
 def test_shared_residual_and_empty(self):
  x=np.array([[1.,2.],[3.,4.],[10.,12.]],dtype=np.float32);centers=np.array([[1.,1.],[9.,10.],[0.,0.]],dtype=np.float32)
  p,h,m=summarize_bag(x,np.array([0,0,1]),centers)
  np.testing.assert_allclose(p,[2/3,1/3,0]);np.testing.assert_allclose(h,[[1,2],[1,2],[0,0]]);np.testing.assert_array_equal(m,[1,1,0])
 def test_mask_and_both_prototype_gradients(self):
  x=torch.randn(3,16,1024);p=torch.rand(3,16);p=p/p.sum(1,keepdim=True);m=torch.ones(3,16,dtype=torch.bool);m[:,-2:]=False
  for joint in [False,True]:
   net=PrototypeRisk(joint).eval();r=net(x,p,m);self.assertEqual(r.shape,(3,));r.sum().backward();self.assertTrue(all(v.grad is not None for v in net.parameters()))
   y=x.clone();y[:,-2:]=10000;torch.testing.assert_close(r,net(y,p,m))
   with self.assertRaises(ValueError):net(x,p,torch.zeros_like(m))
 def test_offset_zero_gradient_and_parameter_match(self):
  groups={str(i):[i] for i in range(7)};ct=torch.randn(3,7);pa=torch.randn(3,25,1280);base=torch.randn(3,requires_grad=True)
  counts={}
  for arm in ['B1','B2','B3','B4']:
   net=increment_model(arm,7,groups).eval();delta=net(ct,pa);torch.testing.assert_close(delta,torch.zeros_like(delta))
   r=offset_risk(base,delta);torch.testing.assert_close(r,base);r.sum().backward();self.assertIsNone(base.grad)
   self.assertTrue(all(v.grad is not None for v in net.parameters()),arm);counts[arm]=sum(v.numel() for v in net.parameters())
  self.assertLess(abs(counts['B3']/counts['B4']-1),.01)
 def test_nested_crossfit_patients(self):
  event=np.tile([0,1],30);pool=np.arange(50);seen=[]
  for _,comp,held,fit,stop in crossfit_parts(pool,event):
   self.assertFalse(set(comp)&set(held));self.assertEqual(set(comp),set(fit)|set(stop));self.assertFalse(set(fit)&set(stop));seen.extend(held)
  self.assertEqual(sorted(seen),pool.tolist())
 def test_pair_tied_event_censor(self):
  out=pair_metrics(np.array([2.,2.,0.]),np.array([1.,1.,3.]),np.array([1,0,1]));self.assertAlmostEqual(out['cindex'],.75)
if __name__=='__main__':unittest.main()
