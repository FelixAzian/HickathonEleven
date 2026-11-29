"""Evaluate independent human emotion labels without using hidden contest targets.

No downloaded model weights are used. Models and vectorizers are fitted from
scratch, and groups are held out before any text vectorizer is fitted.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[2]
ALPHAS = (0.1, 1.0, 10.0, 100.0)
TARGETS = ("valence", "arousal")


def ccc(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    covariance = np.mean((y - y.mean()) * (pred - pred.mean()))
    denominator = y.var() + pred.var() + (y.mean() - pred.mean()) ** 2
    return float(2 * covariance / denominator) if denominator > 0 else 0.0


def metrics(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    y_std, pred_std = float(np.std(y)), float(np.std(pred))
    correlation = (float(np.corrcoef(y, pred)[0, 1])
                   if y_std > 1e-12 and pred_std > 1e-12 else 0.0)
    return {
        "n": len(y),
        "ccc": ccc(y, pred),
        "pearson": correlation,
        "mae": float(np.mean(np.abs(y - pred))),
        "truth_mean": float(np.mean(y)),
        "truth_std": y_std,
        "pred_mean": float(np.mean(pred)),
        "pred_std": pred_std,
    }


def load_emobank():
    frame = pd.read_csv(ROOT / "external/EmoBank/corpus/emobank.csv")
    frame = frame.dropna(subset=["text", "V", "A"]).copy()
    frame["group"] = frame["id"].str.split("_").str[0]
    frame["valence"] = (frame["V"] - 1.0) / 4.0
    frame["arousal"] = (frame["A"] - 1.0) / 4.0
    return frame[["text", "group", *TARGETS]]


def load_canadian():
    ratings = pd.read_csv(ROOT / "external/emotionTranscripts/fullCodingData.csv")
    clips = pd.read_csv(ROOT / "external/emotionTranscripts/hansardExtractedVideoTranscripts.csv")
    frame = clips.merge(ratings, left_on="ID_main", right_on="Video", validate="one_to_one")
    frame["valence"] = frame[[f"t{i}SentAvg" for i in (1, 2, 3)]].mean(axis=1) / 10.0
    frame["arousal"] = frame[[f"t{i}ActAvg" for i in (1, 2, 3)]].mean(axis=1) / 10.0
    return frame.rename(columns={"english": "text", "Date": "group"})[
        ["text", "group", *TARGETS]
    ].dropna()


def group_split(frame):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
    train_dev, test = next(splitter.split(frame, groups=frame["group"]))
    subset = frame.iloc[train_dev]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=2027)
    train_local, dev_local = next(splitter.split(subset, groups=subset["group"]))
    train, dev = train_dev[train_local], train_dev[dev_local]
    groups = [set(frame.iloc[i]["group"]) for i in (train, dev, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    return train, dev, test


def vectorizer():
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=100_000,
        sublinear_tf=True, strip_accents="unicode", dtype=np.float64,
    )


def train_and_evaluate(frame, name):
    train, dev, test = group_split(frame)
    vec = vectorizer()
    x_train = vec.fit_transform(frame.iloc[train]["text"])
    x_dev = vec.transform(frame.iloc[dev]["text"])
    x_test = vec.transform(frame.iloc[test]["text"])
    y_train = frame.iloc[train][list(TARGETS)].to_numpy()
    y_dev = frame.iloc[dev][list(TARGETS)].to_numpy()
    y_test = frame.iloc[test][list(TARGETS)].to_numpy()
    selected = {}
    report = {"dataset": name, "n_train": len(train), "n_dev": len(dev),
              "n_test": len(test), "n_groups": int(frame["group"].nunique()),
              "vocabulary_size": len(vec.vocabulary_), "targets": {}}
    for k, target in enumerate(TARGETS):
        dev_scores = {}
        for alpha in ALPHAS:
            model = Ridge(alpha=alpha, solver="lsqr").fit(x_train, y_train[:, k])
            dev_scores[str(alpha)] = metrics(y_dev[:, k], model.predict(x_dev))
        best_alpha = max(ALPHAS, key=lambda a: dev_scores[str(a)]["ccc"])
        model = Ridge(alpha=best_alpha, solver="lsqr").fit(x_train, y_train[:, k])
        pred = model.predict(x_test)
        report["targets"][target] = {
            "selected_alpha": best_alpha,
            "dev_by_alpha": dev_scores,
            "test": metrics(y_test[:, k], pred),
            "test_constant": metrics(y_test[:, k], np.full(len(test), y_train[:, k].mean())),
        }
        selected[target] = model
    return report, vec, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "felix_work/outputs/transfer_study/metrics.json")
    args = parser.parse_args()
    corpora = {"emobank": load_emobank(), "canadian": load_canadian()}
    studies, fitted = {}, {}
    for name, frame in corpora.items():
        studies[name], vec, models = train_and_evaluate(frame, name)
        fitted[name] = (vec, models)
        print(name, {target: round(studies[name]["targets"][target]["test"]["ccc"], 4)
                     for target in TARGETS}, flush=True)
    for source, (vec, models) in fitted.items():
        destination = next(name for name in corpora if name != source)
        frame = corpora[destination]
        features = vec.transform(frame["text"])
        studies[source]["transfer_to_" + destination] = {
            target: metrics(frame[target], models[target].predict(features))
            for target in TARGETS
        }
        print(source, "->", destination,
              {target: round(studies[source]["transfer_to_" + destination][target]["pearson"], 4)
               for target in TARGETS}, flush=True)
    challenge = pd.read_csv(
        ROOT / "data/x_train_final.csv",
        usecols=["source", "clean_text", "nrc_V_mean", "nrc_A_mean"],
    )
    challenge = challenge.groupby("source", group_keys=False).sample(n=1000, random_state=2026)
    for name, (vec, models) in fitted.items():
        features = vec.transform(challenge["clean_text"].fillna(""))
        studies[name]["unlabeled_challenge_diagnostic"] = {}
        for source, positions in challenge.groupby("source").indices.items():
            studies[name]["unlabeled_challenge_diagnostic"][source] = {
                "mean_known_terms": float(np.mean(np.diff(features[positions].indptr))),
                "targets": {},
            }
            for target, nrc_column in (("valence", "nrc_V_mean"), ("arousal", "nrc_A_mean")):
                pred = models[target].predict(features[positions])
                nrc = challenge.iloc[positions][nrc_column].to_numpy()
                studies[name]["unlabeled_challenge_diagnostic"][source]["targets"][target] = {
                    "mean": float(np.mean(pred)), "std": float(np.std(pred)),
                    "min": float(np.min(pred)), "max": float(np.max(pred)),
                    "correlation_with_nrc_not_ground_truth": float(np.corrcoef(pred, nrc)[0, 1]),
                }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(studies, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
