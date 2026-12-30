import unittest
import numpy as np
import pandas as pd
from gates import original, experiment, FEATURES, scores
from interventions import masks


class GateInvariants(unittest.TestCase):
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

    def test_scores_ignore_outcomes(self):
        d = self.d.query('seed==10').copy()
        from summarize import check
        check(d)
        cal, test = [d[d.role == r].reset_index(drop=True) for r in ('cal','test')]
        _, expected = scores(cal[FEATURES], test[FEATURES])
        test.loc[:, ['label','swap','before','current']] = 0
        _, actual = scores(cal[FEATURES], test[FEATURES])
        pd.testing.assert_frame_equal(expected, actual)
        d.loc[d.index[0], 'role'] = 'bad'
        with self.assertRaises(AssertionError):
            check(d)


class ReferenceSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = pd.read_csv('head_traces.csv.gz')
        cls.g = pd.read_csv('gates.csv')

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


class Counterfactuals(unittest.TestCase):
    def test_unique_images(self):
        from summarize import ceilings, WIDTHS
        a = pd.DataFrame({'before':[1,1,1], 'current':[0,0,1], 'label':[1,1,1]})
        for name, n in WIDTHS.items():
            for j in range(n):
                a[f'{name}_{j}'] = [int(name=='boundary'), int(name=='pair'), int(name!='drop')]
        m = ceilings(a)
        self.assertEqual((m['lost'],m['boundary'],m['union'],m['union_at_risk']), (2,1,2,1))

    def test_support_sizes(self):
        import importlib.util
        if importlib.util.find_spec('torch') is None:
            self.skipTest('CPU training extra required')
        import torch
        from ceiling import alternatives
        rank = torch.arange(25).expand(3,2,25)
        actions = list(alternatives([(rank,None)]*2))
        self.assertEqual(len(actions), 30)
        for kind, force in actions:
            chosen = next(iter(force.values()))
            self.assertEqual(len(chosen), 2 if kind == 'pair' else 1)
            for ids in chosen.values():
                self.assertEqual(ids[0].unique().numel(), 4 if kind=='drop' else 5)


class SavedRuns(unittest.TestCase):
    def test_recomputed_counts(self):
        from summarize import summary
        for tag in ['native', 'avx2']:
            d = pd.read_csv(f'{tag}_retrained.csv.gz')
            a = pd.read_csv(f'{tag}_actions.csv.gz')
            saved = pd.read_csv(f'{tag}_summary.csv')
            self.assertEqual(set(d.seed), set(range(10,30)))
            self.assertEqual(set(a.seed), set(d.seed))
            pd.testing.assert_frame_equal(pd.DataFrame(summary(d,a)), saved, atol=1e-9)
