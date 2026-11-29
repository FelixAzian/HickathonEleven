import unittest

import numpy as np

from felix_work.scripts.portable_vad_probe import FEATURES, bootstrap_delta, extract_features


class PortableVadProbeTests(unittest.TestCase):
    def test_empty_and_repeated_lexicon_hits(self):
        lexicon = {"good": np.array([0.9, 0.6, 0.7]),
                   "bad": np.array([0.1, 0.8, 0.3])}
        empty = dict(zip(FEATURES, extract_features("unknown", lexicon)))
        self.assertEqual(empty["nrc_word_coverage"], 0)
        self.assertEqual(empty["nrc_V_mean"], 0.5)
        hit = dict(zip(FEATURES, extract_features("good good bad unknown", lexicon)))
        self.assertAlmostEqual(hit["nrc_word_coverage"], 0.75)
        self.assertAlmostEqual(hit["nrc_V_mean"], (0.9 + 0.9 + 0.1) / 3)
        self.assertAlmostEqual(hit["nrc_A_fraction_above_060"], 1 / 3)

    def test_identical_candidates_have_zero_gain(self):
        truth = np.array([0.1, 0.3, 0.6, 0.9])
        pred = np.array([0.2, 0.4, 0.5, 0.8])
        result = bootstrap_delta(truth, pred, pred, np.array(["a", "a", "b", "b"]), 20)
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["ci_95"], [0, 0])


if __name__ == "__main__":
    unittest.main()
