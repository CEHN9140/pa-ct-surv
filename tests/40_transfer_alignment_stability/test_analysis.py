import unittest
import numpy as np
import pandas as pd
import torch
from unittest.mock import patch
import warnings
from sksurv.util import Surv
import analysis
from torch.utils.data import Dataset
from analysis import fit_probe,inner_splits,zscore,collect_teacher
from model.radiomics import RadiomicsTeacher


class DiagnosticsTest(unittest.TestCase):
    def test_failed_candidate_is_excluded_and_recorded(self):
        original=analysis.CoxPHSurvivalAnalysis
        class UnstableCox(original):
            def fit(self,x,y):
                if self.alpha==1.:warnings.warn('simulated overflow',RuntimeWarning)
                return super().fit(x,y)
        rng=np.random.default_rng(9);x=rng.normal(size=(60,3));event=np.tile([0,1],30)
        y=Surv.from_arrays(event.astype(bool),np.arange(1.,61.))
        with patch.object(analysis,'CoxPHSurvivalAnalysis',UnstableCox):
            _,alpha,records=fit_probe(x,y,'cox',event)
        self.assertNotEqual(alpha,1.)
        self.assertIsNone(records[0]['score']);self.assertEqual(len(records[0]['failures']),3)

    def test_target_calibration_uses_training_only(self):
        r=np.array([1.,3.,1000.]);z=zscore(r,np.array([0,1]))
        np.testing.assert_allclose(z,[-1.,1.,998.])

    def test_probe_recovers_known_linear_target(self):
        rng=np.random.default_rng(123);x=rng.normal(size=(90,3));y=2*x[:,0]-x[:,1]
        model,alpha,records=fit_probe(x,y,'regression',np.tile([0,1],45))
        self.assertGreater(np.corrcoef(model.predict(x),y)[0,1],.999)
        self.assertEqual(len(records),6);self.assertIn(alpha,[r['alpha'] for r in records])
        held=[]
        for a,b in inner_splits(np.tile([0,1],45)):
            self.assertFalse(set(a)&set(b));held.extend(b)
        self.assertEqual(sorted(held),list(range(90)))

    def test_hook_vectors_reconstruct_fused_risk(self):
        torch.manual_seed(4);model=RadiomicsTeacher(4,'crossattention',feature_groups={'a':[0,1],'b':[2,3]})
        class Data(Dataset):
            def __init__(self):self.x=torch.randn(3,4);self.p=torch.randn(3,25,1280)
            def __len__(self):return 3
            def __getitem__(self,i):return self.x[i],self.p[i],torch.tensor(1.),torch.tensor(3.),str(i)
        value=collect_teacher(model,Data(),torch.device('cpu'))
        self.assertEqual(value['pa'].shape,(3,256));self.assertEqual(value['descriptors'].shape,(3,4))
        self.assertTrue(np.isfinite(value['descriptors']).all())
        self.assertFalse(model.fusion._forward_pre_hooks)


if __name__=='__main__':unittest.main()
