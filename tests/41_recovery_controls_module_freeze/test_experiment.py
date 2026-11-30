import unittest
import numpy as np
import torch
from module_freeze import Pa_Model,freeze,frozen_state,ARMS
from controls import paired_interval


class InterventionTests(unittest.TestCase):
    def test_frozen_post_still_passes_upstream_gradient(self):
        torch.manual_seed(123);m=Pa_Model(model_name='abmil',feature_dim=1280,abmil_dropout=.25)
        freeze(m,'freeze_post');before=frozen_state(m,'freeze_post')
        optimizer=torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=5e-4)
        m(torch.randn(3,25,1280))[0].square().sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.mil.compression.parameters()))
        self.assertTrue(all(p.grad is None for p in m.mil.post_compression.parameters()))
        optimizer.step();after=frozen_state(m,'freeze_post')
        self.assertTrue(all(torch.equal(v,after[k]) for k,v in before.items()))

    def test_freeze_reenables_previous_branch_parameters(self):
        m=Pa_Model(model_name='abmil',feature_dim=1280,abmil_dropout=.25)
        for arm in ARMS:
            freeze(m,arm)
            self.assertTrue(all(p.requires_grad for p in m.mil.risk_head.parameters()))
        freeze(m,'baseline');self.assertTrue(all(p.requires_grad for p in m.parameters()))

    def test_identical_risks_have_zero_bootstrap_difference(self):
        import pandas as pd
        c=pd.DataFrame(dict(split=np.repeat(range(5),8),time=np.tile(np.arange(1,9),5),event=np.tile([1,0],20)))
        risks={f:-c.time.to_numpy(float) for f in range(5)}
        got=paired_interval(c,risks,risks,20)
        self.assertEqual(got['delta'],0.);self.assertEqual(got['lower'],0.);self.assertEqual(got['upper'],0.)


if __name__=='__main__':unittest.main()
