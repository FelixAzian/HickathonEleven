import unittest

from felix_work.scripts.feature_compatibility_audit import CATEGORIES, classify, nrc_statistics


class FeatureCompatibilityAuditTest(unittest.TestCase):
    def test_classification_gates(self):
        self.assertEqual(classify("glove_mean_00")[0], CATEGORIES[2])
        self.assertEqual(classify("nrc_V_median")[0], CATEGORIES[3])
        self.assertEqual(classify("ctx_high_arousal_fraction")[0], CATEGORIES[0])
        self.assertEqual(classify("en_confrontation_density")[0], CATEGORIES[1])

    def test_nrc_statistics_and_no_hit_defaults(self):
        lexicon = {"good": (.8, .6, .5), "bad": (.2, .7, .4)}
        result = nrc_statistics("good bad unknown", lexicon)
        self.assertAlmostEqual(result["nrc_word_coverage"], 2 / 3)
        self.assertAlmostEqual(result["nrc_V_mean"], .5)
        self.assertAlmostEqual(result["nrc_V_std"], .3)
        self.assertAlmostEqual(result["nrc_A_fraction_above_060"], .5)
        empty = nrc_statistics("unknown", lexicon)
        self.assertEqual(empty["nrc_V_mean"], .5)
        self.assertEqual(empty["nrc_V_std"], 0)
        self.assertEqual(empty["nrc_V_fraction_above_060"], 0)


if __name__ == "__main__":
    unittest.main()
