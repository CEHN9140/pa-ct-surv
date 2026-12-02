import unittest
import numpy as np
import torch
from probability import fit_baseline,log_bins,probability_kl
class ProbabilityTest(unittest.TestCase):
 def test_normalization_shift_and_patientwise(self):
  r=np.array([.2,-.4,.9,.3]);t=np.array([12.,30.,48.,70.]);e=np.array([1,1,1,0]);base=fit_baseline(r,t,e)
  q=log_bins(torch.tensor(r),base);torch.testing.assert_close(q.exp().sum(1),torch.ones(4,dtype=torch.float64));self.assertTrue(torch.isfinite(q).all())
  torch.testing.assert_close(q,log_bins(torch.tensor(r+20),fit_baseline(r+20,t,e)),atol=1e-12,rtol=1e-12)
  torch.testing.assert_close(q[0:1],log_bins(torch.tensor(r[0:1]),base))
 def test_kl_gradients_and_zero_hazard(self):
  teacher=torch.tensor([.4,.1],requires_grad=True);student=torch.tensor([.1,.8],requires_grad=True);base=(.3,np.array([.1,.5]))
  lt=log_bins(teacher,base);ls=log_bins(student,base);loss=probability_kl(ls,lt);self.assertGreaterEqual(float(loss),-1e-12);loss.backward();self.assertIsNone(teacher.grad);self.assertTrue(torch.isfinite(student.grad).all())
  self.assertAlmostEqual(float(probability_kl(ls,ls)),0.,places=10)
  for h in [np.array([0.,0.]),np.array([0.,.2])]:
   z=log_bins(torch.tensor([-40.,40.]),(0.,h));self.assertTrue(torch.isfinite(z).all());torch.testing.assert_close(z.exp().sum(1),torch.ones(2,dtype=torch.float64))
if __name__=='__main__':unittest.main()
