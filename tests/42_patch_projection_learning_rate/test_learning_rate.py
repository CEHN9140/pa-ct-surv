from copy import deepcopy
import unittest
import torch
from torch import nn
from run import branch_optimizer


class LearningRateTests(unittest.TestCase):
    def test_group_split_preserves_moments_and_scales_only_projection_update(self):
        torch.manual_seed(7);model=nn.Sequential(nn.Linear(4,3),nn.Tanh(),nn.Linear(3,1))
        x=torch.randn(9,4);target=torch.randn(9,1)
        opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
        (model(x)-target).square().mean().backward();opt.step();opt.zero_grad()
        state=deepcopy(opt.state_dict());weights=deepcopy(model.state_dict())
        a=deepcopy(model);b=deepcopy(model)
        oa=branch_optimizer(a,a[0],state,1e-4);ob=branch_optimizer(b,b[0],state,5e-5)
        for pa,pb in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(oa.state[pa]['exp_avg'],ob.state[pb]['exp_avg'])
            self.assertEqual(int(ob.state[pb]['step']),1)
        for m,o in [(a,oa),(b,ob)]:
            o.zero_grad();(m(x)-target).square().mean().backward();o.step()
        torch.testing.assert_close(a[2].weight,b[2].weight,atol=0.,rtol=0.)
        torch.testing.assert_close(b[0].weight-weights['0.weight'],.5*(a[0].weight-weights['0.weight']),atol=3e-8,rtol=1e-3)
        self.assertEqual([g['lr'] for g in ob.param_groups],[1e-4,5e-5])

    def test_zero_rate_freezes_parameters_and_reenables_for_next_arm(self):
        m=nn.Sequential(nn.Linear(4,3),nn.Linear(3,1));opt=torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=5e-4)
        (m(torch.ones(2,4))).sum().backward();opt.step();opt.zero_grad();state=deepcopy(opt.state_dict())
        branch_optimizer(m,m[0],state,0.)
        self.assertFalse(any(p.requires_grad for p in m[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in m[1].parameters()))
        branch_optimizer(m,m[0],state,1e-6)
        self.assertTrue(all(p.requires_grad for p in m.parameters()))


if __name__=='__main__':unittest.main()
