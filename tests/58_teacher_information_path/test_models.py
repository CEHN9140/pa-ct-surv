import unittest
from unittest.mock import patch
import torch
from protocol import *
from models import MatchedTeacher,uniform_forward,value_readout


class MatchedTest(unittest.TestCase):
    def build(self,variant):
        torch.manual_seed(123)
        return MatchedTeacher(14,variant=variant,feature_groups={str(i):[2*i,2*i+1] for i in range(7)},dropout=.25).eval()

    def test_shared_initialization(self):
        models={v:self.build(v) for v in ['A','B','C','D']}
        base=models['C'].state_dict()
        for v in ['A','B','D']:
            for key,value in base.items():torch.testing.assert_close(value,models[v].state_dict()[key],rtol=0,atol=0)

    def test_uniform_C_exactly_matches_B(self):
        b,c=self.build('B'),self.build('C')
        x=torch.randn(2,14);p=torch.randn(2,25,1280)
        with torch.no_grad(),patch.object(c.coattn,'forward',uniform_forward(c.coattn)):
            torch.testing.assert_close(c(x,p)[0],b(x,p)[0],atol=1e-6,rtol=1e-6)

    def test_both_modalities_receive_fused_gradient(self):
        for v in ['A','B']:
            model=self.build(v)
            x=torch.randn(2,14,requires_grad=True);p=torch.randn(2,25,1280,requires_grad=True)
            model(x,p)[0].sum().backward()
            self.assertGreater(float(x.grad.norm()),0.)
            self.assertGreater(float(p.grad.norm()),0.)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main()
