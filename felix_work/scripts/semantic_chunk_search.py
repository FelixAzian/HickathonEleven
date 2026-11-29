"""Compare scratch semantic chunkers and pooling rules on held-out human ratings.

EmoBank document targets below are constructed from sentence ratings. They are
not the competition's hidden labels, so this experiment cannot prove a gain
on the leaderboard.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from felix_work.scripts.chunk_hypothesis import (load_sentences, make_pseudodocs,
                              paired_cluster_interval, semantic_chunks,
                              sentence_chunks, fixed_chunks)
from felix_work.scripts.train_transfer import ROOT, TARGETS, ccc, group_split, metrics


ALPHAS = (0.1, 1.0, 10.0, 100.0)
WEIGHTS = ("tokens", "words", "characters", "uniform", "intensity")


def pool(pred, chunks, scheme):
    if scheme == "tokens":
        weight = np.array([n for text, n in chunks], dtype=float)[:, None]
    elif scheme == "words":
        weight = np.array([len(text.split()) for text, _ in chunks], dtype=float)[:, None]
    elif scheme == "characters":
        weight = np.array([len(text) for text, _ in chunks], dtype=float)[:, None]
    elif scheme == "uniform":
        weight = np.ones((len(chunks), 1))
    elif scheme == "intensity":
        count = np.array([n for text, n in chunks], dtype=float)[:, None]
        weight = count * (0.05 + np.abs(pred - 0.5))
    else:
        raise ValueError(scheme)
    weight = np.maximum(weight, 1e-12)
    return (pred * weight).sum(axis=0) / weight.sum(axis=0)


def fit_sentence_model(train, dev):
    def flatten(docs):
        return ([text for doc in docs for text in doc["sentences"]],
                np.vstack([doc["labels"] for doc in docs]))

    train_text, train_y = flatten(train)
    dev_text, dev_y = flatten(dev)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                 max_features=100_000, sublinear_tf=True,
                                 strip_accents="unicode")
    x_train = vectorizer.fit_transform(train_text)
    x_dev = vectorizer.transform(dev_text)
    models, alpha = [], []
    for col in range(2):
        fitted = [Ridge(alpha=a, solver="lsqr").fit(x_train, train_y[:, col])
                  for a in ALPHAS]
        scores = [ccc(dev_y[:, col], model.predict(x_dev)) for model in fitted]
        index = int(np.argmax(scores))
        models.append(fitted[index])
        alpha.append(ALPHAS[index])

    projection = TruncatedSVD(n_components=64, n_iter=5, random_state=2026)
    projection.fit(x_train)
    vectors = normalize(projection.transform(x_train))
    similarities = []
    offset = 0
    for doc in train:
        end = offset + len(doc["sentences"])
        similarities.extend(np.sum(vectors[offset:end - 1] * vectors[offset + 1:end], axis=1))
        offset = end
    thresholds = {q: float(np.quantile(similarities, q)) for q in (0.2, 0.35, 0.5)}
    return vectorizer, models, projection, thresholds, alpha


def chunk_configurations(vectorizer, projection, thresholds):
    yield "whole", None
    yield "fixed_60", lambda doc: fixed_chunks(doc, 60)
    yield "fixed_100", lambda doc: fixed_chunks(doc, 100)
    yield "sentence", sentence_chunks
    for quantile, threshold in thresholds.items():
        for minimum, maximum in ((20, 80), (40, 100), (40, 160)):
            name = f"semantic_q{quantile:g}_min{minimum}_max{maximum}"
            yield name, (lambda doc, t=threshold, lo=minimum, hi=maximum:
                         semantic_chunks(doc, vectorizer, projection, t, lo, hi))


def predictions(docs, vectorizer, models, projection, thresholds):
    result, statistics = {}, {}
    for name, splitter in chunk_configurations(vectorizer, projection, thresholds):
        made = ([[(doc["text"], int(doc["counts"].sum()))] for doc in docs]
                if splitter is None else [splitter(doc) for doc in docs])
        flat = [text for chunks in made for text, _ in chunks]
        x = vectorizer.transform(flat)
        pred = np.column_stack([model.predict(x) for model in models])
        starts = np.cumsum([0] + [len(chunks) for chunks in made])
        schemes = ("tokens",) if name == "whole" else WEIGHTS
        for scheme in schemes:
            result[f"{name}_{scheme}"] = np.vstack([
                pool(pred[starts[i]:starts[i + 1]], chunks, scheme)
                for i, chunks in enumerate(made)
            ])
        statistics[name] = {
            "mean_chunks": float(np.mean([len(chunks) for chunks in made])),
            "multi_chunk_fraction": float(np.mean([len(chunks) > 1 for chunks in made])),
        }
    return result, statistics


def targets(docs, scheme):
    return np.vstack([
        np.average(doc["labels"], axis=0,
                   weights=doc["counts"] if scheme == "tokens" else None)
        for doc in docs
    ])


def run():
    docs = make_pseudodocs(load_sentences())
    train_i, dev_i, test_i = group_split(pd.DataFrame({"group": [d["source"] for d in docs]}))
    train, dev, test = [[docs[i] for i in indices] for indices in (train_i, dev_i, test_i)]
    vec, models, projection, thresholds, alphas = fit_sentence_model(train, dev)
    dev_pred, dev_stats = predictions(dev, vec, models, projection, thresholds)
    test_pred, test_stats = predictions(test, vec, models, projection, thresholds)
    report = {
        "warning": "Targets are constructed EmoBank sentence averages, not challenge targets.",
        "split": {"train": len(train), "dev": len(dev), "test": len(test),
                  "test_source_documents": len(set(d["source"] for d in test))},
        "selected_ridge_alphas": dict(zip(TARGETS, alphas)),
        "semantic_thresholds": thresholds,
        "dev_chunk_statistics": dev_stats,
        "test_chunk_statistics": test_stats,
        "references": {},
    }
    for reference in ("tokens", "uniform"):
        dev_y, test_y = targets(dev, reference), targets(test, reference)
        selected = {}
        for col, target in enumerate(TARGETS):
            ranked = sorted(dev_pred, key=lambda name: ccc(dev_y[:, col], dev_pred[name][:, col]),
                            reverse=True)
            best = ranked[0]
            selected[target] = {
                "method": best,
                "dev_ccc": float(ccc(dev_y[:, col], dev_pred[best][:, col])),
                "test": metrics(test_y[:, col], test_pred[best][:, col]),
                "whole_test": metrics(test_y[:, col], test_pred["whole_tokens"][:, col]),
                "fixed_60_tokens_test": metrics(test_y[:, col], test_pred["fixed_60_tokens"][:, col]),
                "vs_whole": paired_cluster_interval(
                    test_y[:, col], test_pred[best][:, col],
                    test_pred["whole_tokens"][:, col],
                    np.array([d["source"] for d in test]),
                ),
                "top_dev": [{"method": name, "ccc": float(ccc(dev_y[:, col], dev_pred[name][:, col]))}
                            for name in ranked[:10]],
            }
        report["references"][reference] = selected
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/semantic_chunk_search/metrics.json")
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for reference, per_target in report["references"].items():
        for target, result in per_target.items():
            print(reference, target, result["method"],
                  "dev", round(result["dev_ccc"], 4),
                  "test", round(result["test"]["ccc"], 4),
                  "whole", round(result["whole_test"]["ccc"], 4), flush=True)
    print(args.output)


if __name__ == "__main__":
    main()
