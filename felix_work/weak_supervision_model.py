# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# SPDX-License-Identifier: LGPL-3.0-only
"""Lexicon-anchored weak supervision; no hidden-target calibration is claimed."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.config import ID_COL, NON_FEATURE_COLS, SOURCE_COL, TARGETS


TEACHER_COLUMNS = [
    "nrc_word_coverage", "nrc_hit_count_log",
    "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean",
    "ctx_intensifier_scope_hit_fraction",
] + [
    f"nrc_{dim}_{stat}"
    for dim in ("V", "A")
    for stat in ("mean", "std", "median", "q10", "q90",
                 "fraction_below_040", "fraction_above_060")
]


def student_columns(columns):
    # Keep the student view separate from every NRC/contextual teacher feature.
    return [c for c in columns if c not in NON_FEATURE_COLS
            and not c.startswith(("nrc_", "ctx_", "_"))]


def source_weights(frame):
    counts = frame[SOURCE_COL].value_counts()
    return (len(frame) / (len(counts) * frame[SOURCE_COL].map(counts))).to_numpy(float)


def _teacher_values(frame):
    missing = set(TEACHER_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing teacher columns: {sorted(missing)}")
    values = frame[TEACHER_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite teacher features; cannot interpret weak labels.")
    d = dict(zip(TEACHER_COLUMNS, values.T))
    for name, a in d.items():
        if name == "nrc_hit_count_log":
            valid = (a >= 0) & (a <= 30)
        else:
            valid = (a >= -1e-6) & (a <= 1 + 1e-6)
        if not valid.all():
            raise ValueError(f"Out-of-range teacher feature: {name}")
    return d


class WeakTeacher:
    """Fixed heuristic votes, with their numerical scales fitted on TRAIN only.

    Votes are correlated summaries of the same lexicon, not independent labelers.
    We retain 60% of the mean and allocate 20% to each of two distribution votes.
    These are transparent priors, not coefficients optimized against true labels.
    """

    def __init__(self, negation_strength=0.5, intensifier_strength=0.5):
        self.negation_strength = negation_strength
        self.intensifier_strength = intensifier_strength

    @staticmethod
    def _votes(d, dim):
        mean = d[f"nrc_{dim}_mean"]
        distribution = (.5 * d[f"nrc_{dim}_median"]
                        + .25 * d[f"nrc_{dim}_q10"]
                        + .25 * d[f"nrc_{dim}_q90"])
        balance = (d[f"nrc_{dim}_fraction_above_060"]
                   - d[f"nrc_{dim}_fraction_below_040"])
        return np.column_stack([mean, distribution, balance])

    def fit(self, frame):
        d = _teacher_values(frame)
        valid = d["nrc_hit_count_log"] > 0
        if valid.sum() < 10:
            raise ValueError("At least 10 rows with NRC evidence are required.")
        weights = source_weights(frame)[valid]
        self.centers_, self.scales_, self.anchor_ = [], [], []
        for dim in ("V", "A"):
            votes = self._votes(d, dim)[valid]
            center = np.average(votes, axis=0, weights=weights)
            std = np.sqrt(np.average((votes - center) ** 2, axis=0, weights=weights))
            scale = np.divide(std[0], std, out=np.zeros_like(std), where=std > 1e-8)
            self.centers_.append(center)
            self.scales_.append(scale)
            self.anchor_.append(float(center[0]))
        self.anchor_ = np.array(self.anchor_)
        return self

    def predict(self, frame):
        d = _teacher_values(frame)
        available = d["nrc_hit_count_log"] > 0
        hits = np.expm1(d["nrc_hit_count_log"])
        teacher, confidence = [], []
        for k, dim in enumerate(("V", "A")):
            votes = self._votes(d, dim)
            votes = (votes - self.centers_[k]) * self.scales_[k] + self.anchor_[k]
            votes[:, 0] = d[f"nrc_{dim}_mean"]
            votes = np.clip(votes, 0, 1)
            score = votes @ np.array([.6, .2, .2])

            if dim == "V":
                p = d["ctx_negation_scope_hit_fraction"]
                scoped = d["ctx_negation_scope_valence_mean"]
                # Partial inversion about 0.5; absent scopes contribute exactly zero.
                correction = -2 * self.negation_strength * p * (scoped - .5)
                score += np.clip(correction, -.15, .15)
            else:
                p = d["ctx_intensifier_scope_hit_fraction"]
                upper_gap = np.maximum(d["nrc_A_q90"] - d["nrc_A_mean"], 0)
                score += np.minimum(self.intensifier_strength * p * upper_gap, .05)

            # Reliability is a heuristic, not a calibrated probability/error bar.
            dispersion = d[f"nrc_{dim}_std"] ** 2 / np.maximum(hits, 1)
            reliability = ((.25 + .75 * d["nrc_word_coverage"])
                           * (1 - np.exp(-hits / 5)) / (1 + dispersion / .01))
            disagreement = np.mean((votes - votes[:, :1]) ** 2, axis=1)
            reliability /= 1 + disagreement / .01
            reliability[~available] = 0
            score[~available] = self.anchor_[k]
            teacher.append(np.clip(score, 0, 1))
            confidence.append(np.clip(reliability, 0, 1))
        return np.column_stack(teacher), np.column_stack(confidence)


class WeakEmotionModel:
    """A cautious blend of the teacher and a Ridge student on a separate view."""

    def __init__(self, alpha=100.0, student_share=0.15,
                 negation_strength=0.5, intensifier_strength=0.5):
        if alpha <= 0 or not 0 <= student_share <= 1:
            raise ValueError("alpha must be positive and student_share in [0, 1].")
        if not 0 <= negation_strength <= 1 or not 0 <= intensifier_strength <= 1:
            raise ValueError("Rule strengths must lie in [0, 1].")
        self.alpha = alpha
        self.student_share = student_share
        self.negation_strength = negation_strength
        self.intensifier_strength = intensifier_strength

    def _student_matrix(self, frame, fit=False):
        values = frame[self.student_columns_].to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError("Infinite student feature.")
        if fit:
            self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
            values = self.imputer_.fit_transform(values)
            self.lower_, self.upper_ = np.quantile(values, [.005, .995], axis=0)
            values = np.clip(values, self.lower_, self.upper_)
            self.scaler_ = StandardScaler().fit(values)
        else:
            values = self.imputer_.transform(values)
            values = np.clip(values, self.lower_, self.upper_)
        return self.scaler_.transform(values)

    def fit(self, frame):
        self.student_columns_ = student_columns(frame.columns)
        if not self.student_columns_:
            raise ValueError("No independent student features available.")
        self.teacher_ = WeakTeacher(self.negation_strength, self.intensifier_strength).fit(frame)
        labels, confidence = self.teacher_.predict(frame)
        matrix = self._student_matrix(frame, fit=True)
        balance = source_weights(frame)
        self.students_ = []
        for k in range(2):
            weights = balance * confidence[:, k]
            weights /= weights.mean()
            model = Ridge(alpha=self.alpha, solver="cholesky")
            model.fit(matrix, labels[:, k], sample_weight=weights)
            self.students_.append(model)
        self.student_enabled_ = np.ones(2, dtype=bool)
        return self

    def predict_components(self, frame):
        teacher, confidence = self.teacher_.predict(frame)
        matrix = self._student_matrix(frame)
        student = np.clip(np.column_stack([m.predict(matrix) for m in self.students_]), 0, 1)
        share = self.student_share * (1 - confidence)
        absent = frame["nrc_hit_count_log"].to_numpy() == 0
        share[absent] = 1
        share[:, ~self.student_enabled_] = 0
        prediction = np.clip((1 - share) * teacher + share * student, 0, 1)
        return {"prediction": prediction, "teacher": teacher, "student": student,
                "confidence": confidence, "student_share": share}

    def predict(self, frame):
        return self.predict_components(frame)["prediction"]


def make_submission(ids, prediction, template):
    expected = [ID_COL, *TARGETS]
    if list(template.columns) != expected:
        raise ValueError(f"Expected template columns {expected}.")
    ids = pd.Index(ids)
    target_ids = pd.Index(template[ID_COL])
    if ids.has_duplicates or target_ids.has_duplicates or ids.hasnans or target_ids.hasnans:
        raise ValueError("Duplicate or missing IDs.")
    if len(ids) != len(target_ids) or len(ids.difference(target_ids)):
        raise ValueError("Prediction IDs do not match the template.")
    prediction = np.asarray(prediction)
    if prediction.shape != (len(ids), 2) or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction shape or non-finite values.")
    if np.any((prediction < 0) | (prediction > 1)):
        raise ValueError("Predictions must be in [0, 1].")
    result = pd.DataFrame(prediction, index=ids, columns=TARGETS).loc[target_ids]
    result.index.name = ID_COL
    return result.reset_index()
