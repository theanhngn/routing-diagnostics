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
