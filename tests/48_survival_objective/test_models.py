import unittest
import torch
import pandas as pd
from run import SurvivalModel
from objective import pch_loss
class ModelsTest(unittest.TestCase):
 def test_shared_nonPH_initial_function_and_body_gradients(self):
  torch.set_num_threads(1);d=pd.DataFrame(dict(time=[12.]*20+[36.]*20+[72.]*20,event=[1]*60));g={str(i):[i] for i in range(7)}
  torch.manual_seed(123);a=SurvivalModel('ct','C2',7,g,d).eval();torch.manual_seed(123);b=SurvivalModel('ct','C3',7,g,d).eval()
  x=torch.randn(3,7);pa=torch.randn(3,25,1280);za=a(x,pa);zb=b(x,pa);torch.testing.assert_close(za,zb)
  for m,z in [(a,za),(b,zb)]:
   loss=pch_loss(z,torch.tensor([12.,36.,72.]),torch.tensor([1,1,0]));loss.backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
  torch.testing.assert_close(a.net.risk_head[0].weight.grad,b.net.risk_head[0].weight.grad,atol=1e-6,rtol=1e-5)
if __name__=='__main__':unittest.main()
