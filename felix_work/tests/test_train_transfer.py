import unittest

import numpy as np
import pandas as pd

from felix_work.scripts.train_transfer import ccc, group_split, metrics


class TransferStudyTests(unittest.TestCase):
    def test_ccc_identity_and_shift(self):
        values = np.array([0.1, 0.4, 0.8])
        self.assertAlmostEqual(ccc(values, values), 1.0)
        self.assertLess(ccc(values, values + 0.2), 1.0)

    def test_constant_baseline_has_zero_correlation(self):
        result = metrics(np.array([0.2, 0.5, 0.8]), np.full(3, 0.5))
        self.assertEqual(result["pearson"], 0.0)
        self.assertEqual(result["ccc"], 0.0)

    def test_splits_do_not_share_groups(self):
        frame = pd.DataFrame({"group": np.repeat(np.arange(40), 3)})
        train, dev, test = group_split(frame)
        sets = [set(frame.iloc[index]["group"]) for index in (train, dev, test)]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertEqual(len(train) + len(dev) + len(test), len(frame))


if __name__ == "__main__":
    unittest.main()
