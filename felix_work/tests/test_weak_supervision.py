# SPDX-License-Identifier: LGPL-3.0-only
"""Synthetic checks: none of these tests uses hidden competition targets."""

import tempfile
import unittest
from pathlib import Path
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

from src.config import TARGETS
from felix_work.weak_supervision_model import WeakEmotionModel, WeakTeacher, make_submission


def example_frame(n=100, seed=42):
    rng = np.random.default_rng(seed)
    v, a = rng.uniform(.3, .7, (2, n))
    frame = pd.DataFrame({
        "id": np.arange(n), "source": np.where(np.arange(n) % 2, "fr", "en"),
        "nrc_word_coverage": np.full(n, .7), "nrc_hit_count_log": np.full(n, np.log1p(20)),
        "ctx_negation_scope_hit_fraction": np.zeros(n),
        "ctx_negation_scope_valence_mean": np.full(n, .5),
        "ctx_intensifier_scope_hit_fraction": np.zeros(n),
        "glove_mean_00": v + rng.normal(0, .02, n),
        "glove_mean_01": a + rng.normal(0, .02, n),
        "native_exclamation_sentence_fraction": rng.uniform(0, .1, n),
        "_group": np.arange(n),
    })
    for dim, mean in (("V", v), ("A", a)):
        frame[f"nrc_{dim}_mean"] = mean
        frame[f"nrc_{dim}_std"] = .1
        frame[f"nrc_{dim}_median"] = mean
        frame[f"nrc_{dim}_q10"] = mean - .1
        frame[f"nrc_{dim}_q90"] = mean + .1
        frame[f"nrc_{dim}_fraction_above_060"] = mean - .2
        frame[f"nrc_{dim}_fraction_below_040"] = .8 - mean
    return frame


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.frame = example_frame()
        self.teacher = WeakTeacher().fit(self.frame)

    def test_absent_negation_scope_is_ignored(self):
        changed = self.frame.copy()
        changed["ctx_negation_scope_valence_mean"] = .99
        np.testing.assert_array_equal(self.teacher.predict(self.frame)[0], self.teacher.predict(changed)[0])

    def test_positive_negation_lowers_valence_only(self):
        changed = self.frame.copy()
        changed["ctx_negation_scope_hit_fraction"] = .5
        changed["ctx_negation_scope_valence_mean"] = .8
        before = self.teacher.predict(self.frame)[0]
        after = self.teacher.predict(changed)[0]
        self.assertTrue(np.all(after[:, 0] < before[:, 0]))
        np.testing.assert_array_equal(after[:, 1], before[:, 1])

    def test_negative_negation_raises_valence(self):
        changed = self.frame.copy()
        changed["ctx_negation_scope_hit_fraction"] = .5
        changed["ctx_negation_scope_valence_mean"] = .2
        self.assertTrue(np.all(self.teacher.predict(changed)[0][:, 0]
                               > self.teacher.predict(self.frame)[0][:, 0]))

    def test_intensifier_raises_arousal_only(self):
        changed = self.frame.copy()
        changed["ctx_intensifier_scope_hit_fraction"] = .5
        before = self.teacher.predict(self.frame)[0]
        after = self.teacher.predict(changed)[0]
        np.testing.assert_array_equal(after[:, 0], before[:, 0])
        self.assertTrue(np.all(after[:, 1] > before[:, 1]))

    def test_dispersion_affects_reliability_not_direction(self):
        changed = self.frame.copy()
        changed["nrc_A_std"] = .4
        before, confidence_before = self.teacher.predict(self.frame)
        after, confidence_after = self.teacher.predict(changed)
        np.testing.assert_array_equal(before, after)
        self.assertTrue(np.all(confidence_after[:, 1] < confidence_before[:, 1]))

    def test_no_nrc_evidence_abstains(self):
        changed = self.frame.iloc[:3].copy()
        changed["nrc_hit_count_log"] = 0
        labels, confidence = self.teacher.predict(changed)
        np.testing.assert_array_equal(confidence, np.zeros((3, 2)))
        np.testing.assert_allclose(labels, np.tile(self.teacher.anchor_, (3, 1)))

    def test_duplicate_feature_is_ignored(self):
        changed = self.frame.copy()
        changed["ctx_high_arousal_fraction"] = .99
        np.testing.assert_array_equal(self.teacher.predict(self.frame)[0], self.teacher.predict(changed)[0])

    def test_invalid_teacher_values_fail(self):
        for value in (np.nan, np.inf, -1., 2.):
            with self.subTest(value=value):
                changed = self.frame.copy()
                changed.loc[0, "nrc_V_mean"] = value
                with self.assertRaises(ValueError):
                    self.teacher.predict(changed)

    def test_too_little_evidence_fails(self):
        with self.assertRaises(ValueError):
            WeakTeacher().fit(self.frame.iloc[:5])


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.frame = example_frame()
        self.model = WeakEmotionModel(alpha=1).fit(self.frame)

    def test_student_has_no_direct_teacher_features_or_ids(self):
        self.assertEqual(set(self.model.student_columns_), {
            "glove_mean_00", "glove_mean_01", "native_exclamation_sentence_fraction"})

    def test_predictions_finite_and_bounded(self):
        prediction = self.model.predict(self.frame)
        self.assertEqual(prediction.shape, (len(self.frame), 2))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue(((prediction >= 0) & (prediction <= 1)).all())

    def test_no_evidence_uses_student(self):
        changed = self.frame.copy()
        changed["nrc_hit_count_log"] = 0
        comp = self.model.predict_components(changed)
        np.testing.assert_array_equal(comp["student_share"], np.ones((len(changed), 2)))
        np.testing.assert_array_equal(comp["prediction"], comp["student"])

    def test_disabled_student_uses_teacher(self):
        self.model.student_enabled_[:] = False
        comp = self.model.predict_components(self.frame)
        np.testing.assert_array_equal(comp["prediction"], comp["teacher"])

    def test_inference_does_not_refit_on_test_batch(self):
        whole = self.model.predict(self.frame)
        chunks = np.concatenate([self.model.predict(self.frame.iloc[i:i+7])
                                 for i in range(0, len(self.frame), 7)])
        np.testing.assert_allclose(whole, chunks, atol=1e-12, rtol=0)

    def test_permutation_invariance(self):
        order = np.random.default_rng(5).permutation(len(self.frame))
        np.testing.assert_allclose(self.model.predict(self.frame)[order],
                                   self.model.predict(self.frame.iloc[order]), atol=1e-12, rtol=0)

    def test_serialization(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.joblib"
            joblib.dump(self.model, path)
            np.testing.assert_array_equal(self.model.predict(self.frame), joblib.load(path).predict(self.frame))

    def test_student_missing_values_imputed(self):
        changed = self.frame.copy()
        changed.loc[0, "glove_mean_00"] = np.nan
        self.assertTrue(np.isfinite(self.model.predict(changed)).all())

    def test_bad_parameters_fail(self):
        for params in ({"alpha": 0}, {"student_share": 2}, {"negation_strength": -1}):
            with self.assertRaises(ValueError):
                WeakEmotionModel(**params)


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.template = pd.DataFrame({"id": [3, 1, 2], TARGETS[0]: 0., TARGETS[1]: 0.})
        self.prediction = np.array([[.1, .2], [.3, .4], [.5, .6]])

    def test_template_order_preserved(self):
        result = make_submission([1, 2, 3], self.prediction, self.template)
        self.assertEqual(list(result.columns), list(self.template.columns))
        self.assertEqual(result["id"].tolist(), [3, 1, 2])
        np.testing.assert_array_equal(result[TARGETS], self.prediction[[2, 0, 1]])

    def test_duplicate_missing_extra_ids_rejected(self):
        for ids in ([1, 1, 3], [1, 2, 4], [1, 2], [1, None, 3]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                make_submission(ids, self.prediction, self.template)

    def test_bad_predictions_rejected(self):
        for value in (np.nan, np.inf, -1., 2.):
            bad = self.prediction.copy()
            bad[0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                make_submission([1, 2, 3], bad, self.template)

    def test_bad_template_rejected(self):
        for template in (self.template.drop(columns=TARGETS[1]), self.template.iloc[[0, 0, 2]]):
            with self.assertRaises(ValueError):
                make_submission([1, 2, 3], self.prediction, template)


class CommandLineTests(unittest.TestCase):
    def test_complete_run_with_duplicate_texts_and_dummy_targets(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            train = example_frame()
            train["clean_text"] = [f"training text {i}" for i in range(len(train))]
            duplicates = train.iloc[:10].copy()
            duplicates["id"] += 100
            duplicates["clean_text"] = duplicates["clean_text"].str.upper() + "  "
            train = pd.concat([train, duplicates], ignore_index=True).drop(columns="_group")
            test = example_frame(12, seed=3).drop(columns="_group")
            test["id"] += 1000
            template = pd.DataFrame({"id": test["id"].iloc[::-1].to_numpy(),
                                     TARGETS[0]: -999., TARGETS[1]: 999.})
            train.to_csv(d / "train.csv", index=False)
            test.to_csv(d / "test.csv", index=False)
            template.to_csv(d / "template.csv", index=False)
            command = [sys.executable, "-m", "felix_work.weak_supervision",
                       "--train", str(d / "train.csv"), "--test", str(d / "test.csv"),
                       "--template", str(d / "template.csv"), "--output-dir", str(d / "run"),
                       "--expected-rows", "12", "--max-train-per-source", "50"]
            subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
            audit = json.loads((d / "run/audit.json").read_text())
            self.assertEqual(audit["train_rows_read"], 110)
            self.assertEqual(audit["unique_normalized_training_texts"], 100)
            self.assertEqual(audit["fit_dev_text_group_overlap"], 0)
            self.assertIsNone(audit["real_target_ccc"])
            self.assertFalse(audit["test_used_for_fitting"])
            submitted = pd.read_csv(d / "run/submission_weak_supervision.csv")
            pd.testing.assert_series_equal(submitted["id"], template["id"])
            self.assertTrue(((submitted[TARGETS] >= 0) & (submitted[TARGETS] <= 1)).all().all())
            original = (d / "run/submission_weak_supervision.csv").read_bytes()
            repeated = subprocess.run(command, cwd=root, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertEqual(original, (d / "run/submission_weak_supervision.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
