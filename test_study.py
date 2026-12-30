import unittest
import pandas as pd
from study import train, metrics


class Routing(unittest.TestCase):
    def test_replay(self):
        d = pd.concat(train(0))
        self.assertTrue(d.image.is_unique)
        same = d.overlap == 5
        self.assertTrue(same.any())
        self.assertTrue((d.current[same] == d.historical[same]).all())
        for a, b in zip(d.current_ids, d.sixth_ids):
            self.assertEqual(len(set(a.split()) & set(b.split())), 4)
        for m in metrics(d):
            self.assertLessEqual(m['repairs'], m['forgotten'])
            self.assertLessEqual(m['damage'], m['retained'])


class Counterfactuals(unittest.TestCase):
    def test_overlap_and_cost(self):
        import numpy as np
        from interventions import masks
        a = np.broadcast_to(np.arange(25) < 5, (6, 25))
        b = np.array([np.roll(a[0], i) for i in range(6)])
        for method, mask in masks(a, b, np.random.default_rng(7)):
            if method not in ['union', 'shared']:
                self.assertTrue((mask.sum(2) == 5).all())
                self.assertTrue(((mask & a[:, None]).sum(2) == (a & b).sum(1)[:, None]).all())

    def test_frozen_replay_and_seed(self):
        import numpy as np
        from interventions import compare
        def probe(d, s, v, now, old):
            self.assertFalse(v.flags.writeable)
            snapshot = [a.copy() for a in (s,v,now,old)]
            run = lambda: list(compare(s, v, now, old, np.random.default_rng(0), 3))
            first = run()
            d['label'] = -1
            for a,b in zip(first, run()):
                np.testing.assert_array_equal(a[1], b[1])
            for a,b in zip(snapshot, (s,v,now,old)):
                np.testing.assert_array_equal(a, b)
        list(train(1, capture=probe))

    def test_denominators(self):
        import numpy as np
        from audit import summarize
        d = pd.DataFrame(dict(label=[1], before=[0], current=[1], historical=[0]))
        m = summarize(d, np.array([[0]]), np.array([[5]]))
        self.assertTrue(np.isnan(m['recovery']) and np.isnan(m['harm']))
        self.assertEqual(m['loss'], 1)

    def test_published_trace(self):
        d = pd.concat(train(seed=0)).reset_index(drop=True)
        expected = pd.read_csv('traces.csv').query('seed==0')
        pd.testing.assert_frame_equal(d, expected, atol=1e-12, rtol=1e-12)


class PilotReport(unittest.TestCase):
    def test_paired_heads(self):
        d = pd.read_csv('pilot.csv')
        keys = ['seed','task','layer','head']
        paired = d.pivot(index=keys, columns='method', values='calls').dropna(subset=['near'])
        self.assertEqual(len(paired), 80)
        self.assertTrue((paired.near == paired.random_gate).all())
        noop = d[d.method == 'noop']
        self.assertTrue((noop.repaired + noop.harmed == 0).all())
        self.assertTrue((d.repaired <= d.forgotten).all())
        self.assertTrue((d.harmed <= d.retained).all())
