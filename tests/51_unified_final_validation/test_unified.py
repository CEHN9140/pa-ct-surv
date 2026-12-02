import unittest,tempfile,copy
from pathlib import Path
import numpy as np,pandas as pd,torch
from unified import risk_average,fit_seed
from shared import train as old_train
from loss import cox_loss
class UnifiedTest(unittest.TestCase):
 def test_average_uses_training_statistics_only(self):
  a=np.array([1.,3.,100.]);b=np.array([2.,6.,-100.]);idx=np.array([0,1]);out,cal=risk_average(a,b,idx)
  np.testing.assert_allclose(out[:2],[-1,1]);aa=a.copy();aa[2]=1000
  changed,new=risk_average(aa,b,idx);np.testing.assert_allclose(out[:2],changed[:2]);self.assertEqual(cal,new)
 def test_seed123_trajectory_compatibility_and_repeatability(self):
  torch.set_num_threads(1);x=torch.tensor(np.random.default_rng(0).normal(size=(64,3)),dtype=torch.float32);c=pd.DataFrame(dict(time=np.arange(1.,65.),event=np.tile([0,1],32)))
  torch.manual_seed(123);base=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.ReLU(),torch.nn.Dropout(.25),torch.nn.Linear(4,1));call=lambda m,ii,d:m(x[ii].to(d)).squeeze(-1);idx=np.arange(64);device=torch.device('cpu')
  def objective(r,ii):
   loss=cox_loss(r,torch.tensor(c.iloc[ii].time.to_numpy(),dtype=torch.float32),torch.tensor(c.iloc[ii].event.to_numpy()));return loss,{'cox_loss':loss,'total_loss':loss}
  with tempfile.TemporaryDirectory() as tmp:
   a,_=old_train(copy.deepcopy(base),call,c,idx,Path(tmp)/'old',device,epochs=1)
   b,_=fit_seed(copy.deepcopy(base),call,c,idx,Path(tmp)/'new',device,objective,seed=123,epochs=1)
   bb,_=fit_seed(copy.deepcopy(base),call,c,idx,Path(tmp)/'repeat',device,objective,seed=123,epochs=1)
   other,_=fit_seed(copy.deepcopy(base),call,c,idx,Path(tmp)/'different',device,objective,seed=456,epochs=1)
   for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=1e-7,rtol=1e-6);torch.testing.assert_close(b.state_dict()[k],bb.state_dict()[k])
   self.assertTrue(any(not torch.equal(v,other.state_dict()[k]) for k,v in b.state_dict().items()))
if __name__=='__main__':unittest.main()
