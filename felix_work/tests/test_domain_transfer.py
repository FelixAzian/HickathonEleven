import unittest

import numpy as np

from felix_work.scripts.domain_transfer import load_parliament
from felix_work.scripts.evaluate_nrc_reference import lexical_mean
from felix_work.scripts.make_domain_submission import blend_ranks, chunk_text
from felix_work.scripts.train_transfer import group_split


class DomainTransferTests(unittest.TestCase):
    def test_parliament_has_both_languages_and_valid_labels(self):
        frame = load_parliament()
        self.assertEqual(frame.language.value_counts().to_dict(), {"en": 707, "fr": 313})
        labels = frame[["valence", "arousal"]].to_numpy()
        self.assertTrue(np.logical_and(labels >= 0, labels <= 1).all())

    def test_date_groups_are_disjoint(self):
        frame = load_parliament().query("language == 'en'").reset_index(drop=True)
        splits = group_split(frame)
        group_sets = [set(frame.iloc[index].group) for index in splits]
        self.assertFalse(group_sets[0] & group_sets[1])
        self.assertFalse(group_sets[0] & group_sets[2])
        self.assertFalse(group_sets[1] & group_sets[2])

    def test_chunk_weights_sum_to_original_word_count(self):
        text = "One two three. Four five six seven eight nine ten? Eleven twelve!"
        chunks = chunk_text(text, word_limit=4)
        self.assertEqual(sum(weight for _, weight in chunks), len(text.split()))
        self.assertTrue(all(weight <= 4 for _, weight in chunks))
        self.assertEqual(chunk_text(""), [("", 1)])

    def test_blend_preserves_baseline_moments_without_clipping(self):
        base = np.array([0.30, 0.40, 0.50, 0.60, 0.70])
        new = np.array([0.55, 0.43, 0.58, 0.44, 0.65])
        mixed = blend_ranks(base, new, 0.4)
        self.assertAlmostEqual(mixed.mean(), base.mean())
        self.assertAlmostEqual(mixed.std(), base.std())
        np.testing.assert_array_equal(blend_ranks(base, new, 0), base)

    def test_lexical_reference_uses_rescaled_unigrams_and_neutral_fallback(self):
        lexicon = {"joy": (0.9, 0.7), "calm": (0.7, 0.2)}
        np.testing.assert_allclose(lexical_mean("Joy, joy and calm!", lexicon),
                                   [(0.9 + 0.9 + 0.7) / 3, (0.7 + 0.7 + 0.2) / 3])
        np.testing.assert_array_equal(lexical_mean("unknown", lexicon), [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
