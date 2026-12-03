"""Meaningful invariance and gradient tests for the experiment-local extension."""
import unittest
import torch
from run import VariableTeacher, pamt_alignment_loss
from model.radiomics import RadiomicsTeacher


class ProtocolTests(unittest.TestCase):
    def test_top25_original_forward_and_gradient(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)
        groups={str(i):list(range(i*2,(i+1)*2)) for i in range(7)}
        base=RadiomicsTeacher(14,fusion_type='crossattention',feature_groups=groups,
                             alignment_topk=2).eval()
        candidate=VariableTeacher(14,fusion_type='crossattention',feature_groups=groups,
                                  alignment_topk=2).eval()
        candidate.load_state_dict(base.state_dict())
        ct=torch.randn(1,14)
        pa=torch.randn(1,25,1280)
        old,new=base(ct,pa),candidate(ct,pa)
        for x,y in zip(old,new):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
        (old[0].sum()+10*old[-1]).backward()
        (new[0].sum()+10*new[-1]).backward()
        for (n,p),(m,q) in zip(base.named_parameters(),candidate.named_parameters()):
            self.assertEqual(n,m)
            if p.grad is not None:
                torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
        for count in [10,50,100,200,500]:
            with torch.no_grad():
                out=candidate(ct,torch.randn(1,count,1280))
            self.assertTrue(all(torch.isfinite(x).all() for x in out))

    def test_topk_definition_and_boundary(self):
        q=torch.randn(2,25,8,requires_grad=True)
        c=torch.randn(2,7,8,requires_grad=True)
        scores=(q@c.transpose(-2,-1)).log_softmax(-1)
        for k in range(1,8):
            expected=-scores.sort(descending=True).values[...,:k].sum(-1).mean()
            actual=pamt_alignment_loss(q,c,topk=k)
            torch.testing.assert_close(actual,expected)
        uniform=torch.zeros(1,25,7,requires_grad=True)
        loss=-uniform.log_softmax(-1).sum(-1).mean()
        loss.backward()
        torch.testing.assert_close(uniform.grad,torch.zeros_like(uniform.grad),atol=1e-7,rtol=0)


if __name__=='__main__':
    unittest.main()
