import unittest
import torch
from models import UniformReaderTeacher,FusionPoolingTeacher,uniform_readout


class UniformTests(unittest.TestCase):
    def test_eval_mean_and_training_dropout_location(self):
        torch.set_num_threads(1);torch.manual_seed(123)
        mha=torch.nn.MultiheadAttention(256,1,dropout=.25,batch_first=True)
        q=torch.randn(2,25,256);c=torch.randn(2,7,256)
        v=torch.nn.functional.linear(c,mha.in_proj_weight[512:],mha.in_proj_bias[512:])
        mha.eval();h=uniform_readout(mha,q,c)
        expected=mha.out_proj(v.mean(1,keepdim=True)).expand_as(h)
        torch.testing.assert_close(h,expected)
        # Same random state must reproduce dropout on [B,25,7] weights before AV.
        mha.train();torch.manual_seed(9);h=uniform_readout(mha,q,c)
        torch.manual_seed(9)
        a=torch.nn.functional.dropout(torch.full((2,25,7),1/7),p=.25,training=True)
        torch.testing.assert_close(h,mha.out_proj(a@v),atol=0,rtol=0)
        h.square().sum().backward()
        g=mha.in_proj_weight.grad
        self.assertEqual(float(g[:512].abs().sum()),0.)
        self.assertGreater(float(g[512:].norm()),0.)

    def test_backbone_and_cross_control(self):
        groups={str(i):[2*i,2*i+1] for i in range(7)}
        torch.manual_seed(123);base=FusionPoolingTeacher(14,groups,'token_concat','max',dropout=.25).eval()
        rng=torch.random.get_rng_state()
        for mode in ('cross','uniform'):
            torch.manual_seed(123);m=UniformReaderTeacher(14,groups,4,mode,dropout=.25).eval()
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            for k,v in base.state_dict().items():torch.testing.assert_close(v,m.state_dict()[k],atol=0,rtol=0)
            ct=torch.randn(3,14,requires_grad=True);pa=torch.randn(3,25,1280,requires_grad=True)
            out=m(ct,pa)
            if mode=='cross':torch.testing.assert_close(out[0],base(ct,pa)[0],atol=0,rtol=0)
            (out[0].square().mean()+.1*out[3]).backward()
            for g in (ct.grad,pa.grad):self.assertTrue(torch.isfinite(g).all());self.assertGreater(float(g.norm()),0.)


if __name__=='__main__':unittest.main()
