import unittest
import numpy as np
import torch
from objective import exposure,pch_loss,pch_survival,pch_rmst,cox_survival
class HazardTest(unittest.TestCase):
 def test_exact_exposure_and_right_closed_boundary(self):
  t=torch.tensor([12.,24.,36.,60.,72.]);d,k=exposure(t)
  torch.testing.assert_close(d,torch.tensor([[12.,0,0],[24.,0,0],[24.,12,0],[24.,36,0],[24.,36,12]]));self.assertEqual(k.tolist(),[0,0,1,1,2])
 def test_density_loss_gradient(self):
  z=torch.log(torch.tensor([[.01,.02,.03],[.02,.03,.04]],requires_grad=True));z.retain_grad()
  t=torch.tensor([36.,72.]);e=torch.tensor([1.,0.]);loss=pch_loss(z,t,e)
  want=((.01*24+.02*12-np.log(.02))+(.02*24+.03*36+.04*12))/2
  self.assertAlmostEqual(float(loss),want,places=5);loss.backward();self.assertTrue(torch.isfinite(z.grad).all())
 def test_constant_hazard_survival_and_integral(self):
  z=np.log(np.array([[.02,.02,.02],[.01,.01,.01]]));s=pch_survival(z,[12,36,60]);np.testing.assert_allclose(s,np.exp(-np.array([.02,.01])[:,None]*np.array([12,36,60])))
  np.testing.assert_allclose(pch_rmst(z,60),(1-np.exp(-np.array([.02,.01])*60))/np.array([.02,.01]))
 def test_breslow_survival_training_only(self):
  r=np.zeros(3);s=cox_survival(r,np.array([1.,2.,3.]),np.array([1,1,0]),np.zeros(2),[.5,1,2,4])
  np.testing.assert_allclose(s,np.tile(np.exp(-np.array([0,1/3,1/3+1/2,1/3+1/2])),(2,1)))
if __name__=='__main__':unittest.main()
