from copy import deepcopy
import unittest
import torch
from experiment import LowRankLinear,install_lowrank,restore_optimizer,freeze_modules,select_state,Pa_Model,RadiomicsTeacher


class InterventionTests(unittest.TestCase):
    def test_zero_residual_reconstructs_original_projection(self):
        torch.manual_seed(123);base=torch.nn.Linear(1280,512);layer=LowRankLinear(base,16);x=torch.randn(2,25,1280)
        torch.testing.assert_close(layer(x),base(x),atol=0.,rtol=0.)
        self.assertEqual(sum(p.numel() for p in layer.parameters()),28672)
        self.assertEqual(set(dict(layer.named_buffers())),{'weight','bias'})

    def test_adapter_preserves_other_moments_and_keeps_base_fixed(self):
        torch.manual_seed(123);model=Pa_Model(model_name='abmil',feature_dim=1280,abmil_dropout=.25)
        x=torch.randn(3,25,1280);optimizer=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
        model(x)[0].square().mean().backward();optimizer.step();optimizer.zero_grad()
        moment=optimizer.state[model.mil.risk_head.weight]['exp_avg'].clone()
        saved=deepcopy(optimizer.state_dict());optimizer=restore_optimizer(model,saved)
        adapter=install_lowrank(model,optimizer);base=adapter.weight.clone()
        torch.testing.assert_close(moment,optimizer.state[model.mil.risk_head.weight]['exp_avg'])
        self.assertNotIn(adapter.A,optimizer.state);self.assertNotIn(adapter.B,optimizer.state)
        model(x)[0].square().mean().backward();optimizer.step()
        self.assertTrue(torch.equal(adapter.weight,base));self.assertGreater(float(adapter.B.abs().sum()),0.)
        actual={id(p) for g in optimizer.param_groups for p in g['params']}
        self.assertEqual(actual,{id(p) for p in model.parameters()})

    def test_frozen_fusion_passes_gradients_to_both_branches(self):
        torch.manual_seed(4);m=RadiomicsTeacher(4,fusion_type='crossattention',feature_groups={'a':[0,1],'b':[2,3]},alignment_topk=2)
        freeze_modules(m,['fusion']);initial=select_state(m,['fusion'])
        optimizer=torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=5e-4)
        risk=m(torch.randn(3,4),torch.randn(3,25,1280))[0];risk.square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.ct_encoders.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.pa_branch.compression.parameters()))
        optimizer.step();after=select_state(m,['fusion'])
        self.assertTrue(all(torch.equal(v,after[k]) for k,v in initial.items()))


if __name__=='__main__':unittest.main()
