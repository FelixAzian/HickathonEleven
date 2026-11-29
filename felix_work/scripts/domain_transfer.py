"""Grouped parliamentary transfer benchmark using only human text ratings.

The final holdout is never used to select features or regularization. All
vectorizers and regressors are fitted from scratch; no model weights are loaded.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from felix_work.scripts.train_transfer import ROOT, TARGETS, ccc, group_split, load_emobank, metrics


def load_parliament():
    ratings = pd.read_csv(ROOT / "external/emotionTranscripts/fullCodingData.csv")
    clips = pd.read_csv(ROOT / "external/emotionTranscripts/hansardExtractedVideoTranscripts.csv")
    frame = clips.merge(ratings, left_on="ID_main", right_on="Video", validate="one_to_one")
    frame["valence"] = frame[[f"t{i}SentAvg" for i in (1, 2, 3)]].mean(axis=1) / 10
    frame["arousal"] = frame[[f"t{i}ActAvg" for i in (1, 2, 3)]].mean(axis=1) / 10
    frame["language"] = np.where(frame["French"].eq(1), "fr", "en")
    frame["text"] = np.where(frame["language"].eq("fr"), frame["floor"], frame["english"])
    frame = frame.rename(columns={"Date": "group"})
    return frame[["text", "group", "language", *TARGETS]].dropna().reset_index(drop=True)


def make_features(train_text, dev_text, test_text, kind):
    params = {
        "word": dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=50000),
        "char": dict(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=80000),
    }
    kinds = ("word", "char") if kind == "both" else (kind,)
    matrices = [[], [], []]
    for name in kinds:
        vectorizer = TfidfVectorizer(
            sublinear_tf=True, strip_accents="unicode", dtype=np.float64,
            **params[name],
        )
        matrices[0].append(vectorizer.fit_transform(train_text))
        matrices[1].append(vectorizer.transform(dev_text))
        matrices[2].append(vectorizer.transform(test_text))
    return tuple(hstack(parts, format="csr") for parts in matrices)


def benchmark(frame):
    train, dev, test = group_split(frame)
    split = {"train": train, "dev": dev, "test": test}
    selected = {}
    report = {
        "n": {name: len(index) for name, index in split.items()},
        "groups": {name: int(frame.iloc[index].group.nunique()) for name, index in split.items()},
        "candidates": {}, "selected": {},
        "test_labels": frame.iloc[test][list(TARGETS)].to_dict(orient="list"),
    }
    for kind in ("word", "char", "both"):
        x_train, x_dev, x_test = make_features(
            *(frame.iloc[split[name]].text for name in ("train", "dev", "test")), kind,
        )
        for target in TARGETS:
            for alpha in (0.1, 1.0, 10.0, 100.0):
                model = Ridge(alpha=alpha, solver="lsqr").fit(x_train, frame.iloc[train][target])
                key = f"{target}_{kind}_{alpha}"
                report["candidates"][key] = {
                    "dev": metrics(frame.iloc[dev][target], model.predict(x_dev)),
                }
                selected[key] = (model, x_test)
    for target in TARGETS:
        best = max((k for k in selected if k.startswith(target + "_")),
                   key=lambda k: report["candidates"][k]["dev"]["ccc"])
        model, x_test = selected[best]
        report["selected"][target] = {
            "candidate": best,
            "test": metrics(frame.iloc[test][target], model.predict(x_test)),
            "test_predictions": model.predict(x_test).tolist(),
            "test_constant": metrics(frame.iloc[test][target],
                                     np.full(len(test), frame.iloc[train][target].mean())),
        }
    return report, split


def benchmark_emobank_to_canadian(frame, split):
    emobank = load_emobank()
    train, dev, test = split["train"], split["dev"], split["test"]
    result = {}
    for kind in ("word", "char", "both"):
        x_train, x_dev, x_test = make_features(
            emobank.text, frame.iloc[dev].text, frame.iloc[test].text, kind,
        )
        for target in TARGETS:
            for alpha in (0.1, 1.0, 10.0, 100.0):
                model = Ridge(alpha=alpha, solver="lsqr").fit(x_train, emobank[target])
                key = f"{target}_{kind}_{alpha}"
                result[key] = {
                    "dev": metrics(frame.iloc[dev][target], model.predict(x_dev)),
                    "test": metrics(frame.iloc[test][target], model.predict(x_test)),
                    "test_predictions": model.predict(x_test).tolist(),
                }
    return {
        target: {"candidate": best,
                 "test": result[best]["test"], "dev": result[best]["dev"],
                 "test_predictions": result[best]["test_predictions"]}
        for target in TARGETS
        for best in [max((k for k in result if k.startswith(target + "_")),
                         key=lambda k: result[k]["dev"]["ccc"])]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/domain_transfer/metrics.json")
    args = parser.parse_args()
    corpus = load_parliament()
    report = {}
    for language in ("en", "fr"):
        frame = corpus.loc[corpus.language.eq(language)].reset_index(drop=True)
        report[language], split = benchmark(frame)
        if language == "en":
            report[language]["emobank_reference"] = benchmark_emobank_to_canadian(frame, split)
        print(language, {target: round(report[language]["selected"][target]["test"]["ccc"], 4)
                         for target in TARGETS}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
