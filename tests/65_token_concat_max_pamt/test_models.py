import unittest
import torch
from protocol import TOPKS
from models import TokenConcatMaxPAMT,FusionPoolingTeacher


class AlignmentTests(unittest.TestCase):
    def test_same_backbone_and_risks_for_every_topk(self):
        torch.set_num_threads(1)
        groups={str(i):[2*i,2*i+1] for i in range(7)}
        torch.manual_seed(123)
        base=FusionPoolingTeacher(14,groups,'token_concat','max',dropout=.25).eval()
        rng=torch.random.get_rng_state();ct=torch.randn(3,14);pa=torch.randn(3,25,1280)
        with torch.no_grad():ref=base(ct,pa)[0]
        for k in TOPKS:
            torch.manual_seed(123);m=TokenConcatMaxPAMT(14,groups,k,dropout=.25).eval()
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            for key,value in base.state_dict().items():
                torch.testing.assert_close(value,m.state_dict()[key],rtol=0,atol=0)
            q=m.pa_projection(m.pa_branch.compression(pa))
            c=torch.stack([e(ct[:,idx]) for e,idx in zip(m.ct_encoders,groups.values())],dim=1)
            output=m(ct,pa)
            torch.testing.assert_close(ref,output[0],atol=0,rtol=0)
            expected=-(q@c.transpose(-2,-1)).log_softmax(-1).topk(k,dim=-1).values.sum(-1).mean()
            torch.testing.assert_close(output[3],expected)
            output[3].backward()
            for grad in (m.pa_projection[0].weight.grad,m.ct_encoders[0][0].weight.grad):
                self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad.norm()),0)
            self.assertEqual([l.out_features for l in m.risk_head if isinstance(l,torch.nn.Linear)],[128,1])


if __name__=='__main__':unittest.main()
