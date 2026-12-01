from types import SimpleNamespace
import unittest
import numpy as np
import torch
from experiment import FixedPCA,fit_pca,build_model,parameter_counts


class ProjectionTests(unittest.TestCase):
    def test_pca_fit_ignores_validation_bags(self):
        rng=np.random.default_rng(123);bags=[torch.tensor(rng.normal(size=(6,8)),dtype=torch.float32) for _ in range(4)]
        a=fit_pca(bags,[0,1,2],3);bags[3]=bags[3]*10000+10000;b=fit_pca(bags,[0,1,2],3)
        np.testing.assert_array_equal(a.mean_,b.mean_);np.testing.assert_array_equal(a.components_,b.components_)
        layer=FixedPCA(a);x=bags[0]
        np.testing.assert_allclose(layer(x).numpy(),a.transform(x.numpy()),rtol=1e-4,atol=1e-5)
        self.assertEqual(list(layer.parameters()),[])

    def test_downstream_budget_and_signed_components(self):
        pca=SimpleNamespace(components_=np.eye(512,1280,dtype=np.float32),mean_=np.zeros(1280,np.float32))
        a=build_model('raw_direct');b=build_model('fixed_pca',pca);c=build_model('learned_projection')
        reference=parameter_counts(c)['downstream_trainable']
        self.assertEqual(parameter_counts(b)['downstream_trainable'],reference)
        self.assertLess(abs(parameter_counts(a)['downstream_trainable']/reference-1),.01)
        b.eval();x=-torch.ones(1,25,1280)
        self.assertTrue((b.mil.compression(x)<0).all())


if __name__=='__main__':unittest.main()
