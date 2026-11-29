"""Grouped, held-out Valence distillation on independent human-rated speeches.

Only the 28 portable numeric coordinates are used by Students. Competition
test rows and labels are never opened, and this script writes no submission.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from felix_work.scripts.domain_transfer import make_features
from felix_work.scripts.make_domain_submission import SHARES, blend_ranks
from felix_work.scripts.portable_vad_probe import FEATURES, load_lexicon, load_rated_clips
from felix_work.scripts.train_transfer import ROOT, load_emobank
from felix_work.scripts.valence_mechanism_study import grouped_ci, score
from felix_work.scripts.valence_signal_study import BLOCKS, extract_blocks, portable_features, PORTABLE_NAMES


STUDENT_WEIGHTS = (0.0, .25, .5, .75, 1.0)
OBJECTIVES = ("mse", "huber", "mse_rank")
TEACHERS = ("hybrid_portable", "hybrid_full")


def numeric_features(frame, lexicon):
    blocks = extract_blocks(frame[["english", "text"]], lexicon, BLOCKS)
    portable = portable_features(blocks)
    full = np.column_stack([blocks[name] for name in BLOCKS])
    nrc = blocks["nrc"]
    return nrc, portable, full


def fit_text_numeric(frame, train, test, numeric, kind, mode):
    x_train, _, x_test = make_features(frame.iloc[train].text, frame.iloc[test].text,
                                       frame.iloc[test].text, kind)
    if mode == "raw_text":
        return Ridge(alpha=.1, solver="lsqr").fit(x_train, frame.iloc[train].valence).predict(x_test)
    values = numeric[mode]
    scaler = StandardScaler().fit(values[train])
    factor = .5 / np.sqrt(values.shape[1])
    train_num = np.clip(scaler.transform(values[train]), -5, 5) * factor
    test_num = np.clip(scaler.transform(values[test]), -5, 5) * factor
    model = Ridge(alpha=.1, solver="lsqr").fit(
        hstack([x_train, csr_matrix(train_num)]), frame.iloc[train].valence)
    return model.predict(hstack([x_test, csr_matrix(test_num)]))


def teacher_oof(frame, indices, groups, numeric, kind, mode, folds=4):
    result = np.full(len(indices), np.nan)
    n_splits = min(folds, len(np.unique(groups[indices])))
    for fit, validation in GroupKFold(n_splits).split(indices, groups=groups[indices]):
        result[validation] = fit_text_numeric(frame, indices[fit], indices[validation],
                                              numeric, kind, mode)
    if not np.isfinite(result).all():
        raise AssertionError("Teacher OOF predictions are incomplete")
    return result


def rank_fit(x, target, random_state=2026):
    """Squared regression plus a fixed logistic pairwise ranking penalty."""
    rng = np.random.default_rng(random_state)
    n, d = x.shape
    left = rng.integers(0, n, size=min(12000, 30 * n))
    right = rng.integers(0, n, size=len(left))
    gap = target[left] - target[right]
    keep = np.abs(gap) > .05
    differences = x[left[keep]] - x[right[keep]]
    directions = np.sign(gap[keep])
    base = Ridge(alpha=10).fit(x, target)
    initial = np.r_[base.coef_, base.intercept_]

    def objective(theta):
        weights, intercept = theta[:d], theta[d]
        residual = x @ weights + intercept - target
        loss = .5 * np.mean(residual ** 2) + 5 * np.sum(weights ** 2) / n
        gradient = np.r_[x.T @ residual / n + 10 * weights / n,
                         np.mean(residual)]
        if len(directions):
            margin = directions * (differences @ weights)
            loss += .05 * np.mean(np.logaddexp(0, -margin))
            gradient[:d] += .05 * (differences.T @ (
                -directions * expit(-margin))) / len(directions)
        return loss, gradient

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options={"maxiter": 300, "ftol": 1e-10})
    if not result.success and not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return result.x


def fit_student(train_x, train_y, teacher_oof_predictions, eval_x, weight, objective):
    scaler = StandardScaler().fit(train_x)
    x_train = np.clip(scaler.transform(train_x), -5, 5)
    x_eval = np.clip(scaler.transform(eval_x), -5, 5)
    soft = (1 - weight) * train_y + weight * teacher_oof_predictions
    if objective == "mse":
        model = Ridge(alpha=10).fit(x_train, soft)
        return model.predict(x_eval)
    if objective == "huber":
        model = HuberRegressor(alpha=10, epsilon=1.5, max_iter=300).fit(x_train, soft)
        return model.predict(x_eval)
    if objective == "mse_rank":
        theta = rank_fit(x_train, soft)
        return x_eval @ theta[:-1] + theta[-1]
    raise ValueError(objective)


def numeric_baselines(x_train, y_train, x_test):
    scaler = StandardScaler().fit(x_train)
    train = np.clip(scaler.transform(x_train), -5, 5)
    test = np.clip(scaler.transform(x_test), -5, 5)
    ridge = Ridge(alpha=10).fit(train, y_train).predict(test)
    hgb = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=7,
                                        min_samples_leaf=20, learning_rate=.035,
                                        l2_regularization=5, random_state=2026)
    nonlinear = hgb.fit(train, y_train).predict(test)
    return ridge, nonlinear


def reference_proxies(frame, train, test, nrc, portable, kind, language):
    y = frame.valence.to_numpy()
    text_test = fit_text_numeric(frame, train, test, {}, kind, "raw_text")
    text_train = fit_text_numeric(frame, train, train, {}, kind, "raw_text")
    lexical_train = nrc[train, FEATURES.index("nrc_V_mean")]
    lexical_test = nrc[test, FEATURES.index("nrc_V_mean")]
    base_train = blend_ranks(lexical_train, text_train, SHARES[language]["valence"])
    base_test = blend_ranks(lexical_test, text_test, SHARES[language]["valence"])
    prior = load_emobank().valence
    v7 = np.clip(prior.mean() + prior.std(ddof=0) *
                 (base_test - base_train.mean()) / base_train.std(), 0, 1)
    if language == "fr":
        return v7, v7.copy()
    hybrid = fit_text_numeric(frame, train, test, {"hybrid_portable": portable},
                              kind, "hybrid_portable")
    return v7, blend_ranks(v7, hybrid, .25)


def choose_on_development(frame, fit, dev, groups, numeric, portable, kind):
    truth = frame.valence.to_numpy()
    teacher_dev = {name: fit_text_numeric(frame, fit, dev, numeric, kind, name)
                   for name in TEACHERS}
    teacher_metrics = {name: score(truth[dev], pred) for name, pred in teacher_dev.items()}
    teacher_choice = max(TEACHERS, key=lambda name: teacher_metrics[name]["pearson"])
    oof = teacher_oof(frame, fit, groups, numeric, kind, teacher_choice, folds=3)
    trials = {}
    for objective in OBJECTIVES:
        for weight in STUDENT_WEIGHTS:
            pred = fit_student(portable[fit], truth[fit], oof, portable[dev], weight, objective)
            trials[f"{objective}:{weight:g}"] = score(truth[dev], pred)
    passing = []
    for objective in OBJECTIVES:
        base = trials[f"{objective}:0"]
        for weight in STUDENT_WEIGHTS[1:]:
            key = f"{objective}:{weight:g}"
            candidate = trials[key]
            if (candidate["pearson"] - base["pearson"] >= .015 and
                    candidate["ccc"] >= base["ccc"] - .01):
                passing.append(key)
    choice = max(passing, key=lambda key: trials[key]["pearson"]) if passing else None
    return teacher_choice, choice, teacher_metrics, trials


def evaluate_language(frame, nrc, portable, full, language):
    local = np.flatnonzero(frame.language.to_numpy() == language)
    subset = frame.iloc[local].reset_index(drop=True)
    nrc, portable, full = nrc[local], portable[local], full[local]
    y, groups = subset.valence.to_numpy(), subset.group.to_numpy()
    kind = "both" if language == "en" else "word"
    outer = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=1234)
    train, test = next(outer.split(subset, groups=groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=4321)
    inner_fit, inner_dev = next(inner.split(train, groups=groups[train]))
    fit, dev = train[inner_fit], train[inner_dev]
    assert not set(groups[train]) & set(groups[test])
    assert not set(groups[fit]) & set(groups[dev])
    numeric = {"hybrid_portable": portable, "hybrid_full": full,
               "hybrid_nrc": nrc,
               "hybrid_nrc_context": portable[:, :21],
               "hybrid_portable_core": portable[:, :22]}
    teacher_choice, student_choice, teacher_dev, student_dev = choose_on_development(
        subset, fit, dev, groups, numeric, portable, kind)
    print(language, "development selected", teacher_choice, student_choice, flush=True)
    oof_teacher = teacher_oof(subset, train, groups, numeric, kind, teacher_choice)
    prediction = {}
    prediction["nrc_ridge"], prediction["nrc_hgb"] = numeric_baselines(
        nrc[train], y[train], nrc[test])
    prediction["portable_ridge"], prediction["portable_hgb"] = numeric_baselines(
        portable[train], y[train], portable[test])
    prediction["nrc_context_ridge"], _ = numeric_baselines(
        portable[train, :21], y[train], portable[test, :21])
    prediction["portable_core_ridge"], _ = numeric_baselines(
        portable[train, :22], y[train], portable[test, :22])
    prediction["raw_text"] = fit_text_numeric(subset, train, test, numeric, kind, "raw_text")
    for mode in ("hybrid_nrc", "hybrid_nrc_context", "hybrid_portable_core", *TEACHERS):
        prediction[mode] = fit_text_numeric(subset, train, test, numeric, kind, mode)
    if language == "fr":
        for representation in ("char", "both"):
            prediction[f"raw_text_{representation}"] = fit_text_numeric(
                subset, train, test, numeric, representation, "raw_text")
            prediction[f"hybrid_portable_{representation}"] = fit_text_numeric(
                subset, train, test, numeric, representation, "hybrid_portable")
    prediction["v7_proxy"], prediction["v8_proxy"] = reference_proxies(
        subset, train, test, nrc, portable, kind, language)
    for objective in OBJECTIVES:
        prediction[f"student_direct_{objective}"] = fit_student(
            portable[train], y[train], oof_teacher, portable[test], 0, objective)
        prediction[f"student_distilled_050_{objective}"] = fit_student(
            portable[train], y[train], oof_teacher, portable[test], .5, objective)
    if student_choice is not None:
        objective, weight = student_choice.split(":")
        prediction["student_selected"] = fit_student(
            portable[train], y[train], oof_teacher, portable[test], float(weight), objective)
        selected_base = prediction[f"student_direct_{objective}"]
        selected_gain = grouped_ci(y[test], prediction["student_selected"],
                                   selected_base, groups[test], repeats=1000)
    else:
        selected_gain = None
    metrics = {name: score(y[test], pred) for name, pred in prediction.items()}
    metrics["hybrid_portable"]["gain_vs_portable_ridge_ci95"] = grouped_ci(
        y[test], prediction["hybrid_portable"], prediction["portable_ridge"], groups[test],
        repeats=1000)
    if student_choice:
        objective = student_choice.split(":")[0]
        metrics["student_selected"]["gain_vs_matching_direct_ci95"] = selected_gain
        metrics["student_selected"]["residual_correlation_vs_direct"] = float(np.corrcoef(
            y[test] - prediction["student_selected"],
            y[test] - prediction[f"student_direct_{objective}"])[0, 1])
    return {"n": len(subset), "n_train": len(train), "n_dev": len(dev), "n_untouched_test": len(test),
            "n_test_dates": len(np.unique(groups[test])),
            "selected_teacher_on_dev": teacher_choice,
            "selected_student_on_dev": student_choice,
            "teacher_development_metrics": teacher_dev,
            "student_development_grid": student_dev,
            "heldout_metrics": metrics,
            "holdout_indices": local[test].tolist()}


def run(lexicon_path):
    columns = pd.read_csv(ROOT / "data/x_train_final.csv", nrows=0).columns
    missing = sorted(set(PORTABLE_NAMES) - set(columns))
    if missing:
        raise ValueError(f"Student features unavailable in competition train: {missing}")
    lexicon = load_lexicon(lexicon_path)
    frame = load_rated_clips()
    nrc, portable, full = numeric_features(frame, lexicon)
    return {"scope": "Valence only; no challenge test read or submission written",
            "target_warning": "Canadian human ratings differ from the unknown contest target",
            "portable_feature_names": list(PORTABLE_NAMES),
            "portable_feature_count_with_interactions": portable.shape[1],
            "all_extracted_feature_count": full.shape[1],
            "results": {lang: evaluate_language(frame, nrc, portable, full, lang)
                        for lang in ("fr", "en")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/valence_distillation_study/metrics.json")
    args = parser.parse_args()
    report = run(args.lexicon_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
