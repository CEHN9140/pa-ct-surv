import unittest
import numpy as np
from shared import nested_order
class DesignTest(unittest.TestCase):
 def test_nested_stratified_prefix(self):
  pool=np.arange(100);strata=np.repeat(['a','b','c','d'],25)
  order=nested_order(pool,strata,123);self.assertEqual(sorted(order),pool.tolist())
  sets=[set(order[:n]) for n in [25,50,75,100]]
  self.assertTrue(all(a<=b for a,b in zip(sets,sets[1:])))
  for n in [25,50,75]:
   counts=np.unique(strata[order[:n]],return_counts=True)[1];self.assertLessEqual(int(counts.max()-counts.min()),1)
  np.testing.assert_array_equal(order,nested_order(pool,strata,123))
if __name__=='__main__':unittest.main()
