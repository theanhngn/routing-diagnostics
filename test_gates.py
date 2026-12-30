import unittest
import numpy as np
import pandas as pd
from gates import original, experiment, FEATURES, scores
from interventions import masks


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = pd.read_csv('head_traces.csv.gz')
        cls.g = pd.read_csv('gates.csv')

    def test_exclusion(self):
        current = np.broadcast_to(np.arange(25)<5,(6,25))
        history = np.array([np.roll(current[0],i) for i in range(6)])
        x = dict(masks(current,history,np.random.default_rng(1)))['exclusive']
        self.assertTrue((x.sum(2)==5).all())
        self.assertTrue(((x & (current|history)[:,None]) == (current&history)[:,None]).all())

    def test_no_image_leakage(self):
        self.assertEqual(self.d.groupby(['seed','image']).role.nunique().max(),1)
        self.assertTrue((self.d.groupby(['seed','image']).size()==4).all())
        self.assertTrue(set(FEATURES).isdisjoint(['label','swap','before','shift','downstream']))

    def test_budget_and_ceiling(self):
        exact = self.g[self.g['mode'].isin(['global','per_head'])]
        by = exact.groupby(['mode','seed','budget'])
        self.assertTrue((by.calls.max()-by.calls.min()<1e-7).all())
        self.assertTrue((exact.repairs<=exact.opportunities+1e-9).all())
        self.assertTrue((exact.query('budget==1').groupby('seed').repairs.std()<1e-8).all())

    def test_replay(self):
        a = pd.DataFrame(experiment(self.d.query('seed==10')))
        b = self.g.query('seed==10').drop(columns='seed').reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-9)

    def test_original(self):
        g = original(pd.read_csv('pilot.csv'))
        self.assertEqual(g.calls.sum(),1720)
        self.assertAlmostEqual(g.p_zero.prod(),.6564,places=4)

    def test_counts(self):
        x = self.d.query("role=='test'")
        repaired = x.query('before==label and current!=label and swap==label')
        self.assertEqual(len(repaired),17)
        self.assertEqual(len(repaired.drop_duplicates(['seed','image'])),12)
        self.assertEqual((x.current!=x.swap).sum(),39)
