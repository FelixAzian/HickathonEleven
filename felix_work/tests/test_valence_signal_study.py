import unittest

import numpy as np
import pandas as pd

from felix_work.scripts.make_valence_signal_submission import fit_numeric, transform_numeric
from felix_work.scripts.valence_signal_study import (
    chunk_features, context_features, extract_blocks, score,
)


class ValenceSignalStudyTests(unittest.TestCase):
    def test_optimal_affine_ccc_is_pearson(self):
        truth = np.array([.2, .4, .8, .6])
        prediction = .1 + .5 * truth
        result = score(truth, prediction)
        self.assertLess(result["ccc"], 1)
        self.assertAlmostEqual(result["pearson"], 1)
        self.assertAlmostEqual(result["optimally_affine_calibrated_ccc"], 1)

    def test_empty_context_has_documented_neutral_fallback(self):
        values = context_features(["unknown"], np.array([np.nan]))
        self.assertEqual(len(values), 16)
        self.assertEqual(values[1], .5)
        self.assertEqual(values[6], .5)
        self.assertTrue(np.isfinite(values).all())

    def test_chunk_weighting_changes_aggregate(self):
        lexicon = {"good": (.9, .5, .5), "bad": (.1, .5, .5)}
        text = "Good. Bad bad bad."
        uniform = chunk_features(text, lexicon, "uniform")
        tokens = chunk_features(text, lexicon, "tokens")
        self.assertAlmostEqual(uniform[0], .5)
        self.assertAlmostEqual(tokens[0], .3)

    def test_subset_extraction_and_transform(self):
        lexicon = {"good": (.9, .5, .5), "bad": (.1, .5, .5)}
        frame = pd.DataFrame({"english": ["Good.", "Bad bad."],
                              "text": ["Good.", "Bad bad."]})
        selected = ("nrc", "context", "chunk_tokens", "political", "length")
        blocks = extract_blocks(frame, lexicon, selected)
        self.assertEqual(set(blocks), set(selected))
        self.assertTrue(all(np.isfinite(matrix).all() for matrix in blocks.values()))
        scalers, train = fit_numeric(blocks)
        test = transform_numeric(blocks, scalers)
        np.testing.assert_allclose(train, test)


if __name__ == "__main__":
    unittest.main()
