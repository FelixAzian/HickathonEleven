# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# SPDX-License-Identifier: LGPL-3.0-only
"""Fit weak supervision, audit pseudo-label agreement, and export a submission."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.config import ID_COL, RANDOM_STATE, SOURCE_COL, TARGETS, TEXT_COL
from felix_work.weak_supervision_model import (
    TEACHER_COLUMNS, WeakEmotionModel, make_submission, student_columns,
)


def load_frame(path, columns, text=False):
    numeric = [c for c in columns if c not in (ID_COL, SOURCE_COL, TEXT_COL)]
    dtype = {c: "float32" for c in numeric}
    dtype.update({ID_COL: "int64", SOURCE_COL: "str"})
    frame = pd.read_csv(path, usecols=columns, dtype=dtype)
    if frame[ID_COL].duplicated().any() or frame[SOURCE_COL].isna().any():
        raise ValueError("Nonunique IDs or missing source.")
    if text:
        if frame[TEXT_COL].isna().any():
            raise ValueError("Missing training text; cannot group duplicates.")
        normalized = frame.pop(TEXT_COL).str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
        groups = pd.util.hash_pandas_object(normalized, index=False).rename("_group")
        frame = pd.concat([frame, groups], axis=1)
    return frame


def summaries(frame, prediction, baseline):
    result = {}
    groups = {"all": np.ones(len(frame), dtype=bool)}
    groups.update({str(s): (frame[SOURCE_COL] == s).to_numpy() for s in frame[SOURCE_COL].unique()})
    for name, mask in groups.items():
        group = {"rows": int(mask.sum())}
        for k, target in enumerate(TARGETS):
            p, b = prediction[mask, k], baseline[mask, k]
            group[target] = {
                "mean": float(p.mean()), "std": float(p.std()),
                "min": float(p.min()), "max": float(p.max()),
                "quantiles_01_10_50_90_99": np.quantile(p, [.01, .1, .5, .9, .99]).tolist(),
                "nrc_mean": float(b.mean()), "nrc_std": float(b.std()),
                "mean_absolute_change_from_nrc": float(np.mean(np.abs(p - b))),
                "fraction_at_boundary": float(np.mean((p == 0) | (p == 1))),
            }
        result[name] = group
    return result


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(args):
    out = args.output_dir
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}. Choose a new directory.")
    header = list(pd.read_csv(args.train, nrows=0).columns)
    features = list(dict.fromkeys([*TEACHER_COLUMNS, *student_columns(header)]))
    columns = [ID_COL, SOURCE_COL, *features]
    print("Loading training data and grouping repeated texts...", flush=True)
    training = load_frame(args.train, [*columns, TEXT_COL], text=True)
    total_rows = len(training)
    training = training.drop_duplicates("_group")
    unique_rows = len(training)
    # Hash ordering yields a reproducible sample across all source blocks.
    training = (training.sort_values("_group").groupby(SOURCE_COL, sort=False)
                .head(args.max_train_per_source).reset_index(drop=True))
    fit_idx, dev_idx = train_test_split(
        np.arange(len(training)), test_size=.2, random_state=RANDOM_STATE,
        stratify=training[SOURCE_COL],
    )
    fit, dev = training.iloc[fit_idx], training.iloc[dev_idx]
    overlap = len(set(fit["_group"]) & set(dev["_group"]))
    if overlap:
        raise AssertionError("Repeated training text crossed the validation split.")
    params = {"alpha": args.alpha, "student_share": args.student_share,
              "negation_strength": args.negation_strength,
              "intensifier_strength": args.intensifier_strength}
    print(f"Training rows: {total_rows}; unique texts: {unique_rows}; used: {len(training)}.", flush=True)
    print("Fitting on the training fold; validation measures pseudo-label agreement ONLY...", flush=True)
    model = WeakEmotionModel(**params).fit(fit)
    comp = model.predict_components(dev)
    fit_labels, fit_conf = model.teacher_.predict(fit)
    audit, enabled = {}, []
    for k, name in enumerate(TARGETS):
        valid = dev["nrc_hit_count_log"].to_numpy() > 0
        target, student = comp["teacher"][valid, k], comp["student"][valid, k]
        constant = np.average(fit_labels[:, k], weights=fit_conf[:, k])
        mse = np.mean((student - target) ** 2)
        constant_mse = np.mean((constant - target) ** 2)
        usable = bool(mse < constant_mse)
        enabled.append(usable)
        audit[name] = {
            "student_mae_to_pseudo_labels": float(np.mean(np.abs(student - target))),
            "student_rmse_to_pseudo_labels": float(np.sqrt(mse)),
            "constant_rmse_to_pseudo_labels": float(np.sqrt(constant_mse)),
            "student_enabled": usable,
        }
        print(f"  {name}: pseudo-label MAE={audit[name]['student_mae_to_pseudo_labels']:.6f}; "
              f"student enabled={usable}", flush=True)
    del model, fit, dev, comp

    print("Refitting on all selected training texts...", flush=True)
    model = WeakEmotionModel(**params).fit(training)
    model.student_enabled_ = np.array(enabled)
    training_by_source = training[SOURCE_COL].value_counts().to_dict()
    train_ids = set(training[ID_COL])
    del training
    print("Loading test features and generating predictions...", flush=True)
    test = load_frame(args.test, columns)
    if train_ids.intersection(test[ID_COL]):
        raise ValueError("Selected training IDs overlap test IDs.")
    comp = model.predict_components(test)
    prediction = comp["prediction"]
    baseline = test[["nrc_V_mean", "nrc_A_mean"]].to_numpy(float)
    template = pd.read_csv(args.template, dtype={ID_COL: "int64"})
    submission = make_submission(test[ID_COL], prediction, template)
    if len(submission) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} prediction rows, got {len(submission)}.")
    if np.any(prediction.std(axis=0) < 1e-5):
        raise ValueError("Degenerate near-constant submission.")

    out.mkdir(parents=True)
    model_path = out / "model.joblib"
    submission_path = out / "submission_weak_supervision.csv"
    joblib.dump(model, model_path, compress=3)
    reloaded = joblib.load(model_path)
    check_idx = np.unique(np.linspace(0, len(test) - 1, min(1000, len(test)), dtype=int))
    np.testing.assert_allclose(reloaded.predict(test.iloc[check_idx]), prediction[check_idx], atol=1e-12, rtol=0)
    submission.to_csv(submission_path, index=False, float_format="%.9f")
    reread = pd.read_csv(submission_path, dtype={ID_COL: "int64"})
    checked = make_submission(reread[ID_COL], reread[TARGETS].to_numpy(), template)
    pd.testing.assert_series_equal(checked[ID_COL], template[ID_COL], check_names=True)
    np.testing.assert_allclose(reread[TARGETS], submission[TARGETS], atol=5.1e-10, rtol=0)

    report = {
        "method": "lexicon_anchored_weak_supervision_v1",
        "real_target_ccc": None,
        "warning": "No true labels. Validation measures imitation of heuristic pseudo-labels only, NOT predictive accuracy or hidden-target CCC. Rule weights and scale are assumptions, not learned target calibration.",
        "parameters": params,
        "teacher_vote_weights": [0.6, 0.2, 0.2],
        "train_rows_read": total_rows, "unique_normalized_training_texts": unique_rows,
        "selected_training_rows": sum(training_by_source.values()),
        "selected_training_rows_by_source": training_by_source,
        "max_train_per_source": args.max_train_per_source,
        "validation_fraction": .2, "random_state": RANDOM_STATE,
        "fit_dev_text_group_overlap": overlap,
        "fit_rows": len(fit_idx), "dev_rows": len(dev_idx),
        "pseudo_label_validation": audit,
        "student_features": model.student_columns_, "teacher_features": TEACHER_COLUMNS,
        "teacher_anchor_means": model.teacher_.anchor_.tolist(),
        "test_used_for_fitting": False,
        "test_without_nrc_evidence": int((test["nrc_hit_count_log"] == 0).sum()),
        "mean_student_blend_share": comp["student_share"].mean(axis=0).tolist(),
        "prediction_summary": summaries(test, prediction, baseline),
        "checks": {"exact_template_columns": True, "exact_template_id_order": True,
                   "unique_ids": True, "finite_predictions": True, "predictions_in_0_1": True,
                   "roundtrip_csv": True, "serialized_model_reproduces_predictions": True},
        "submission_rows": len(submission), "submission_sha256": sha256(submission_path),
        "input_files": {key: {"path": str(path.resolve()), "sha256": sha256(path)}
                        for key, path in (("train", args.train), ("test", args.test), ("template", args.template))},
        "environment": {"python": platform.python_version(), **{
            p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scikit-learn", "joblib")}},
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    diagnostic = pd.DataFrame({ID_COL: test[ID_COL].iloc[check_idx].to_numpy()})
    for label, values in {"nrc": baseline, **comp}.items():
        for k, dim in enumerate(("valence", "arousal")):
            diagnostic[f"{label}_{dim}"] = values[check_idx, k]
    diagnostic.to_csv(out / "diagnostic_sample.csv", index=False, float_format="%.9f")
    print(f"Verified submission: {submission_path.resolve()} ({len(submission)} rows).", flush=True)
    print("No real CCC is available without the competition's hidden labels.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/x_train_final.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/x_test_final.csv"))
    parser.add_argument("--template", type=Path, default=Path("data/y_test_zero.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("felix_work/outputs/weak_supervision_v1"))
    parser.add_argument("--max-train-per-source", type=int, default=50000)
    parser.add_argument("--expected-rows", type=int, default=372812)
    parser.add_argument("--alpha", type=float, default=100.0)
    parser.add_argument("--student-share", type=float, default=.15)
    parser.add_argument("--negation-strength", type=float, default=.5)
    parser.add_argument("--intensifier-strength", type=float, default=.5)
    args = parser.parse_args()
    if args.max_train_per_source < 20 or args.expected_rows < 1:
        parser.error("Need at least 20 training texts per source and a positive test size.")
    with threadpool_limits(limits=4):
        run(args)


if __name__ == "__main__":
    main()
