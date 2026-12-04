import unittest
import numpy as np
from sksurv.metrics import concordance_index_censored
from metrics import *


class BehaviorTest(unittest.TestCase):
    def test_harrell_time_and_risk_ties(self):
        t=np.array([12.,12.,24.,24.,36.,48.]);e=np.array([1,0,1,1,0,1],bool)
        risks=np.array([[2.,2.,1.,0.,-1.,-2.],[1.,1.,1.,1.,1.,1.]])
        i,j=comparable(t,e);code=outcomes(risks,i,j)
        self.assertFalse(any((a,b) in [(2,3),(3,2)] for a,b in zip(i,j)))
        self.assertTrue(any(a==0 and b==1 for a,b in zip(i,j)))
        for k,r in enumerate(risks):
            self.assertAlmostEqual(float(((code[k]+1)/2).mean()),concordance_index_censored(e,t,r)[0])

    def test_credit_decomposition_and_same_cindex_different_errors(self):
        code=np.array([[1,1,-1,-1],[1,-1,1,-1],[0,1,0,-1]])
        result=correction_counts(code,0)
        self.assertEqual(result['corrected'][1],1);self.assertEqual(result['destroyed'][1],1)
        self.assertEqual(result['delta_cindex'][1],0.)
        behavior=pair_behavior(code)
        self.assertAlmostEqual(behavior['error_jaccard'][0,1],1/3)
        self.assertAlmostEqual(behavior['opposite_order'][0,1],.5)
        np.testing.assert_allclose(np.diag(behavior['error_jaccard']),1)

    def test_monotonic_risks_same_rank(self):
        r=np.array([[1.,2.,4.,4.],[12.,14.,18.,18.],[4.,3.,2.,1.]])
        rho=spearman_matrix(r)
        self.assertAlmostEqual(rho[0,1],1.)
        self.assertLess(rho[0,2],0.)


if __name__=='__main__':unittest.main()
