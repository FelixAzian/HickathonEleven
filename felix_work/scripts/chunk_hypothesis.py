"""Test chunking hypotheses on human-rated sentences, not hidden contest labels."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from felix_work.scripts.train_transfer import ALPHAS, ROOT, TARGETS, ccc, group_split, metrics


WINDOW_SIZES = (3, 6, 12, 24)
WORD_RE = re.compile(r"\b\w+\b|[^\w\s]", re.UNICODE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def words(text):
    return WORD_RE.findall(text)


def load_sentences():
    ratings = pd.read_csv(ROOT / "external/EmoBank/corpus/emobank.csv")
    metadata = pd.read_csv(ROOT / "external/EmoBank/corpus/meta.tsv", sep="\t")
    frame = ratings.merge(metadata[["id", "document"]], on="id", validate="one_to_one")
    frame = frame.dropna(subset=["text", "V", "A"]).copy()
    frame = frame[frame["document"] != "SemEval"].copy()
    frame["position"] = pd.to_numeric(
        frame["id"].str.extract(r"_(\d+)_(?:\d+)$")[0], errors="coerce"
    )
    if frame["position"].isna().any():
        raise ValueError("EmoBank document positions are not parseable.")
    frame["valence"] = (frame["V"] - 1) / 4
    frame["arousal"] = (frame["A"] - 1) / 4
    return frame.sort_values(["document", "position"])


def make_pseudodocs(frame):
    documents = []
    for source, group in frame.groupby("document", sort=True):
        rows = group.to_dict("records")
        offset, iteration = 0, 0
        while offset + 3 <= len(rows):
            size = WINDOW_SIZES[iteration % len(WINDOW_SIZES)]
            selected = rows[offset:offset + size]
            if len(selected) < 3:
                break
            texts = [row["text"] for row in selected]
            labels = np.array([[row[target] for target in TARGETS] for row in selected])
            counts = np.array([max(len(words(text)), 1) for text in texts])
            documents.append({"source": source, "sentences": texts,
                              "labels": labels, "counts": counts,
                              "text": " ".join(texts),
                              "target": np.average(labels, axis=0, weights=counts)})
            offset += len(selected)
            iteration += 1
    return documents


def fixed_chunks(doc, size=60):
    tokens = []
    for text in doc["sentences"]:
        tokens.extend(words(text))
    return [(" ".join(tokens[i:i + size]), len(tokens[i:i + size]))
            for i in range(0, len(tokens), size)]


def sentence_chunks(doc):
    return list(zip(doc["sentences"], doc["counts"].tolist()))


def semantic_chunks(doc, vectorizer, projection, threshold,
                    min_words=40, max_words=100):
    sentences = doc["sentences"]
    vectors = normalize(projection.transform(vectorizer.transform(sentences)))
    chunks = []
    pending = [sentences[0]]
    count = int(doc["counts"][0])
    for i in range(1, len(sentences)):
        similarity = float(vectors[i - 1] @ vectors[i])
        next_count = int(doc["counts"][i])
        transition = similarity < threshold and count >= min_words
        too_long = count + next_count > max_words and count >= min_words
        if transition or too_long:
            chunks.append((" ".join(pending), count))
            pending, count = [], 0
        pending.append(sentences[i])
        count += next_count
    if pending:
        chunks.append((" ".join(pending), count))
    return chunks


def fit_ridge(train_text, train_y, dev_text, dev_y):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000,
                          sublinear_tf=True, strip_accents="unicode")
    x_train = vec.fit_transform(train_text)
    x_dev = vec.transform(dev_text)
    best = []
    for k in range(2):
        scores = []
        for alpha in ALPHAS:
            model = Ridge(alpha=alpha, solver="lsqr").fit(x_train, train_y[:, k])
            scores.append(ccc(dev_y[:, k], model.predict(x_dev)))
        best.append(ALPHAS[int(np.argmax(scores))])
    x_all = vec.fit_transform(train_text + dev_text)
    all_y = np.vstack([train_y, dev_y])
    models = [Ridge(alpha=best[k], solver="lsqr").fit(x_all, all_y[:, k])
              for k in range(2)]
    return vec, models, best


def predict(vec, models, texts):
    features = vec.transform(texts)
    return np.column_stack([model.predict(features) for model in models])


def aggregate(predictions, counts, weighting, coverage=None, word_counts=None):
    counts = np.asarray(counts, dtype=float)
    if weighting == "tokens":
        weight = counts
    elif weighting == "words":
        if word_counts is None:
            raise ValueError("Word weights require word counts.")
        weight = np.maximum(np.asarray(word_counts, dtype=float), 1.0)
    elif weighting == "uniform":
        weight = np.ones(len(counts))
    elif weighting == "magnitude":
        weight = counts[:, None] * (0.05 + np.abs(predictions - 0.5))
    elif weighting == "coverage":
        if coverage is None:
            raise ValueError("Coverage weights require per-chunk term coverage.")
        weight = counts * (0.05 + np.minimum(np.asarray(coverage) / counts, 2.0))
    else:
        raise ValueError(weighting)
    if weight.ndim == 1:
        weight = weight[:, None]
    return np.sum(predictions * weight, axis=0) / np.sum(weight, axis=0)


def paired_cluster_interval(truth, first, second, groups, seed=2026, repetitions=1000):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    indices = [np.flatnonzero(groups == group) for group in unique]
    deltas = np.empty(repetitions)
    for repeat in range(repetitions):
        selected = rng.integers(0, len(unique), len(unique))
        take = np.concatenate([indices[i] for i in selected])
        deltas[repeat] = ccc(truth[take], first[take]) - ccc(truth[take], second[take])
    return {"delta": float(ccc(truth, first) - ccc(truth, second)),
            "ci_95": [float(x) for x in np.quantile(deltas, [0.025, 0.975])],
            "n_clusters": len(unique)}


def run():
    sentences = load_sentences()
    docs = make_pseudodocs(sentences)
    doc_frame = pd.DataFrame({"group": [doc["source"] for doc in docs]})
    train_idx, dev_idx, test_idx = group_split(doc_frame)
    splits = [[docs[i] for i in indices] for indices in (train_idx, dev_idx, test_idx)]
    train, dev, test = splits
    doc_vec, doc_models, doc_alphas = fit_ridge(
        [d["text"] for d in train], np.array([d["target"] for d in train]),
        [d["text"] for d in dev], np.array([d["target"] for d in dev]),
    )
    def flatten(split):
        return (sum((d["sentences"] for d in split), []),
                np.vstack([d["labels"] for d in split]))
    train_text, train_y = flatten(train)
    dev_text, dev_y = flatten(dev)
    chunk_vec, chunk_models, chunk_alphas = fit_ridge(
        train_text, train_y, dev_text, dev_y,
    )
    projection = TruncatedSVD(n_components=64, n_iter=5, random_state=2026)
    projection.fit(chunk_vec.transform(train_text + dev_text))
    training_documents = sorted(set(d["source"] for d in train + dev))
    similarities = []
    for source, group in sentences[sentences["document"].isin(training_documents)].groupby("document"):
        vectors = normalize(projection.transform(chunk_vec.transform(group["text"])))
        similarities.extend(np.sum(vectors[:-1] * vectors[1:], axis=1))
    semantic_threshold = float(np.quantile(similarities, 0.35))
    truth = np.vstack([d["target"] for d in test])
    predictions = {
        "constant": np.tile(np.mean([d["target"] for d in train + dev], axis=0), (len(test), 1)),
        "document_model": predict(doc_vec, doc_models, [d["text"] for d in test]),
        "sentence_model_on_whole_document": predict(chunk_vec, chunk_models, [d["text"] for d in test]),
    }
    discrepancy, sizes = [], []
    chunk_statistics = {}
    for method in ("fixed", "sentence", "semantic"):
        made = []
        for doc in test:
            if method == "fixed":
                made.append(fixed_chunks(doc))
            elif method == "sentence":
                made.append(sentence_chunks(doc))
            else:
                made.append(semantic_chunks(doc, chunk_vec, projection, semantic_threshold))
        chunk_statistics[method] = {
            "mean_chunks_per_document": float(np.mean([len(group) for group in made])),
            "mean_tokens_per_chunk": float(np.mean([count for group in made for _, count in group])),
        }
        all_texts = [text for group in made for text, _ in group]
        all_features = chunk_vec.transform(all_texts)
        all_predictions = np.column_stack([m.predict(all_features) for m in chunk_models])
        known_terms = np.diff(all_features.indptr)
        for weighting in ("tokens", "words", "uniform", "magnitude", "coverage"):
            result = []
            start = 0
            for group in made:
                end = start + len(group)
                result.append(aggregate(all_predictions[start:end], [c for _, c in group],
                                        weighting, known_terms[start:end],
                                        [len(re.findall(r"\b\w+\b", text)) for text, _ in group]))
                start = end
            predictions[f"{method}_{weighting}"] = np.vstack(result)
    for i, doc in enumerate(test):
        discrepancy.append(np.abs(predictions["sentence_model_on_whole_document"][i]
                                  - predictions["sentence_tokens"][i]))
        sizes.append(sum(doc["counts"]))
    discrepancy = np.vstack(discrepancy)
    report = {
        "note": "Constructed token-weighted targets from human sentence ratings, not contest targets.",
        "n_source_documents": int(sentences["document"].nunique()),
        "n_pseudodocs": len(docs), "n_train": len(train), "n_dev": len(dev),
        "n_test": len(test), "doc_alphas": doc_alphas, "chunk_alphas": chunk_alphas,
        "semantic_threshold": semantic_threshold,
        "chunk_statistics": chunk_statistics,
        "scores": {name: {target: metrics(truth[:, k], pred[:, k])
                          for k, target in enumerate(TARGETS)}
                   for name, pred in predictions.items()},
        "paired_cluster_bootstrap_vs_whole_text": {
            method: {
                target: paired_cluster_interval(
                    truth[:, k], predictions[method][:, k],
                    predictions["sentence_model_on_whole_document"][:, k],
                    np.array([d["source"] for d in test]),
                ) for k, target in enumerate(TARGETS)
            } for method in ("fixed_tokens", "sentence_tokens", "semantic_tokens",
                             "semantic_magnitude")
        },
        "length_discrepancy": {
            target: {
                "pearson_with_log_tokens": float(np.corrcoef(np.log1p(sizes), discrepancy[:, k])[0, 1]),
                "mean_absolute_gap": float(np.mean(discrepancy[:, k])),
            } for k, target in enumerate(TARGETS)
        },
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "felix_work/outputs/chunk_hypothesis/metrics.json")
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, scores in report["scores"].items():
        print(name, *(f"{t}={scores[t]['ccc']:.3f}" for t in TARGETS))
    print(args.output)


if __name__ == "__main__":
    main()
