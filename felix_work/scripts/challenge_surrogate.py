"""Test whether speech-level features emulate an external chunk-level teacher.

This is a mechanism experiment only. Teacher predictions are not contest labels.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from felix_work.scripts.train_transfer import ROOT, TARGETS, load_canadian, metrics


WORD_RE = re.compile(r"\b\w+\b|[^\w\s]", re.UNICODE)
NON_FEATURES = {"id", "clean_text", "date", "source"}


def teacher():
    ratings = load_canadian()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                 max_features=100_000, sublinear_tf=True,
                                 strip_accents="unicode")
    features = vectorizer.fit_transform(ratings["text"])
    models = {target: Ridge(alpha=0.1, solver="lsqr").fit(features, ratings[target])
              for target in TARGETS}
    return vectorizer, models


def teacher_scores(texts, vectorizer, models, chunk_size=60):
    pieces, weights, counts = [], [], []
    for text in texts:
        tokens = WORD_RE.findall(str(text))
        tokens = tokens or [""]
        local = [tokens[i:i + chunk_size] for i in range(0, len(tokens), chunk_size)]
        pieces.extend(" ".join(part) for part in local)
        weights.extend(len(part) for part in local)
        counts.append(len(local))
    chunk_features = vectorizer.transform(pieces)
    chunk_predictions = np.column_stack([models[t].predict(chunk_features) for t in TARGETS])
    direct_features = vectorizer.transform(texts)
    direct = np.column_stack([models[t].predict(direct_features) for t in TARGETS])
    result = np.empty_like(direct)
    offset = 0
    for i, count in enumerate(counts):
        stop = offset + count
        result[i] = np.average(chunk_predictions[offset:stop], axis=0,
                               weights=weights[offset:stop])
        offset = stop
    return result, direct, np.array(counts)


def feature_sets(frame, target):
    dim = "V" if target == "valence" else "A"
    basic = [f"nrc_{dim}_mean", "nrc_word_coverage", "log_n_words"]
    moments = [c for c in frame if c.startswith(f"nrc_{dim}_") or c in basic]
    if dim == "V":
        moments += ["ctx_valence_abs_adjacent_change", "ctx_emotional_run_mean",
                    "ctx_emotional_run_max", "ctx_negation_scope_hit_fraction",
                    "ctx_negation_scope_valence_mean", "ctx_mixed_valence_local_fraction"]
    else:
        moments += ["ctx_arousal_abs_adjacent_change", "ctx_high_arousal_fraction",
                    "ctx_arousal_mean_negative", "ctx_arousal_mean_positive",
                    "ctx_before_exclamation_arousal_mean", "ctx_intensifier_scope_hit_fraction"]
    moments = list(dict.fromkeys(moments))
    all_numeric = [c for c in frame if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(frame[c])]
    non_nrc = [c for c in all_numeric if not c.startswith(("nrc_", "ctx_"))]
    return {"mean_only": basic, "moments_context": moments,
            "glove_50": [c for c in all_numeric if c.startswith("glove_mean_")],
            "non_nrc": non_nrc,
            "all_without_glove": [c for c in all_numeric if not c.startswith("glove_mean_")],
            "all_214": all_numeric}


def add_interactions(frame, columns, target):
    values = frame[columns].copy()
    dim = "V" if target == "valence" else "A"
    if f"nrc_{dim}_std" in values:
        values["spread_q90_q10"] = frame[f"nrc_{dim}_q90"] - frame[f"nrc_{dim}_q10"]
        values["std_by_log_words"] = frame[f"nrc_{dim}_std"] * frame["log_n_words"]
        adjacent = f"ctx_{'valence' if dim == 'V' else 'arousal'}_abs_adjacent_change"
        if adjacent in values:
            values["adjacent_by_log_words"] = frame[adjacent] * frame["log_n_words"]
    return values


def run():
    frame = pd.read_csv(ROOT / "data/sample_x_test.csv")
    frame = frame[frame["source"].isin(["uk_commons", "us_congress"])].copy()
    frame["normalized_text"] = frame["clean_text"].str.casefold().str.split().str.join(" ")
    frame = frame.drop_duplicates("normalized_text").reset_index(drop=True)
    frame = frame.drop(columns="normalized_text")
    vectorizer, models = teacher()
    score, direct, chunks = teacher_scores(frame["clean_text"].fillna("").tolist(),
                                           vectorizer, models)
    group = frame["source"].astype(str) + ":" + frame["date"].astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=2026)
    train, test = next(splitter.split(frame, groups=group))
    assert not set(group.iloc[train]) & set(group.iloc[test])
    report = {"note": "Evaluation is against Canadian-human-trained chunk teacher, NOT contest truth.",
              "n_rows": len(frame), "n_train": len(train), "n_test": len(test),
              "teacher_chunk_size": 60, "targets": {}}
    length_bins = pd.qcut(frame["log_n_words"], 4, labels=False, duplicates="drop")
    multi_chunk = chunks > 1
    for k, target in enumerate(TARGETS):
        available = feature_sets(frame, target)
        available["length_only"] = ["log_n_words"]
        target_report = {"teacher_direct_vs_chunk": metrics(score[:, k], direct[:, k]),
                         "gap_vs_log_words": float(np.corrcoef(
                             np.abs(score[:, k] - direct[:, k]),
                             frame["log_n_words"])[0, 1]),
                         "gap_vs_log_words_given_multiple_chunks": float(np.corrcoef(
                             np.abs(score[multi_chunk, k] - direct[multi_chunk, k]),
                             frame.loc[multi_chunk, "log_n_words"])[0, 1]),
                         "n_multiple_chunks": int(multi_chunk.sum()),
                         "absolute_gap_by_length_quartile": [
                             {"n": int((length_bins == q).sum()),
                              "median_gap": float(np.median(
                                  np.abs(score[length_bins == q, k] - direct[length_bins == q, k]))),
                              "mean_chunks": float(np.mean(chunks[length_bins == q]))}
                             for q in sorted(length_bins.dropna().unique())
                         ],
                         "n_chunks_mean": float(np.mean(chunks)), "surrogates": {},
                         "residual_corrections": {
                             "uncorrected_direct": metrics(score[test, k], direct[test, k])}}
        for name, columns in available.items():
            values = add_interactions(frame, columns, target) if name != "mean_only" else frame[columns]
            x_train = values.iloc[train]
            x_test = values.iloc[test]
            y_train, y_test = score[train, k], score[test, k]
            ridge = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler(), Ridge(alpha=100.0, solver="lsqr"))
            ridge.fit(x_train, y_train)
            target_report["surrogates"][name + "_ridge"] = metrics(y_test, ridge.predict(x_test))
            if name != "mean_only":
                nonlinear = HistGradientBoostingRegressor(
                    max_iter=100, max_leaf_nodes=15, min_samples_leaf=30,
                    l2_regularization=10.0, random_state=2026,
                )
                nonlinear.fit(x_train, y_train)
                target_report["surrogates"][name + "_nonlinear"] = metrics(
                    y_test, nonlinear.predict(x_test))
            if name in ("length_only", "moments_context", "all_214"):
                residual = score[:, k] - direct[:, k]
                correction = HistGradientBoostingRegressor(
                    max_iter=100, max_leaf_nodes=15, min_samples_leaf=30,
                    l2_regularization=10.0, random_state=2026,
                )
                correction.fit(x_train, residual[train])
                repaired = direct[test, k] + correction.predict(x_test)
                target_report["residual_corrections"][name] = metrics(y_test, repaired)
        report["targets"][target] = target_report
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "felix_work/outputs/chunk_hypothesis/surrogate.json")
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for target, result in report["targets"].items():
        print(target, {name: round(value["ccc"], 3)
                       for name, value in result["surrogates"].items()})
    print(args.output)


if __name__ == "__main__":
    main()
