import unittest
from grid import *


class GridTest(unittest.TestCase):
    def test_full_coverage_without_zero_weight_duplicates(self):
        jobs,aliases=candidates()
        self.assertEqual(len(jobs),144);self.assertEqual(len(aliases),168)
        self.assertEqual(sum(j['reused'] for j in jobs),32)
        self.assertEqual(sum(not j['reused'] for j in jobs)*5,560)
        self.assertEqual(len({j['name'] for j in jobs}),144)
        for p in PATCHES:
            q=aliases[(aliases.patches==p)&(aliases.pamt==0)]
            self.assertEqual(len(q),7);self.assertEqual(q.configuration.nunique(),1)
            self.assertEqual(len(aliases[aliases.patches==p]),42)

    def test_new_outputs_stay_inside_new_experiment(self):
        jobs,_=candidates()
        for j in jobs:
            self.assertIn(j['topk'],TOPKS);self.assertIn(j['pamt'],WEIGHTS)
            if not j['reused']:
                self.assertTrue(Path(j['results']).is_relative_to(HOME))
                self.assertTrue(Path(j['checkpoints']).is_relative_to(HOME))


if __name__=='__main__':unittest.main()
