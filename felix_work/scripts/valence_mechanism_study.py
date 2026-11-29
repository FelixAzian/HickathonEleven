"""Valence-only mechanism and domain-transfer experiments; writes no submission.

Synthetic labels come from human-rated EmoBank sentences. Canadian clip labels
are independent human ratings, not the hidden competition target. All source
documents are split before synthetic examples are generated. Challenge test
rows and challenge labels are never read.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from felix_work.scripts.make_domain_submission import SHARES, blend_ranks
from felix_work.scripts.portable_vad_probe import FEATURES, load_lexicon, load_rated_clips
from felix_work.scripts.train_transfer import ROOT, ccc, load_emobank
from felix_work.scripts.valence_signal_study import extract_blocks, portable_features


WORDS = re.compile(r"\b\w+\b|[^\w\s]", re.UNICODE)
BLOCKS = ("nrc", "context", "chunk_uniform", "chunk_tokens", "political", "length")


def score(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    pearson = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-12 else 0.0
    spearman = float(spearmanr(y, p).statistic) if np.std(p) > 1e-12 else 0.0
    return {"n": len(y), "pearson": pearson, "spearman": spearman,
            "ccc": float(ccc(y, p)),
            "optimal_affine_ccc": max(0.0, pearson)}


def source_sentences():
    ratings = pd.read_csv(ROOT / "external/EmoBank/corpus/emobank.csv")
    metadata = pd.read_csv(ROOT / "external/EmoBank/corpus/meta.tsv", sep="\t")
    frame = ratings.merge(metadata[["id", "document"]], on="id", validate="one_to_one")
    frame = frame.dropna(subset=["text", "V", "document"]).copy()
    frame = frame.loc[frame.document.ne("SemEval")].copy()
    frame["position"] = pd.to_numeric(frame.id.str.extract(r"_(\d+)_(?:\d+)$")[0], errors="coerce")
    if frame.position.isna().any():
        raise ValueError("Unparseable EmoBank sentence position")
    frame["valence"] = (frame.V - 1) / 4
    frame["words"] = frame.text.map(lambda text: max(1, len(WORDS.findall(text))))
    return frame.sort_values(["document", "position"])


def make_documents(sentences, augment=False, seed=2026):
    docs = []
    rows = []
    for source, part in sentences.groupby("document", sort=True):
        members = part.to_dict("records")
        rows.extend(members)
        offset = 0
        for size in (3, 6, 12, 24) * 20:
            selected = members[offset:offset + size]
            if len(selected) < 3:
                break
            docs.append(document(selected, source))
            offset += len(selected)
    if augment:
        rng = np.random.default_rng(seed)
        low = [row for row in rows if row["valence"] < .45]
        high = [row for row in rows if row["valence"] > .55]
        if low and high:
            for repeat in range(min(700, len(docs))):
                n = int(rng.choice((4, 8, 12)))
                selected = [low[int(rng.integers(len(low)))] if i % 2 == 0
                            else high[int(rng.integers(len(high)))] for i in range(n)]
                docs.append(document(selected, f"contrast_{repeat}"))
    return docs


def document(rows, source):
    labels = np.asarray([row["valence"] for row in rows], float)
    lengths = np.asarray([row["words"] for row in rows], float)
    texts = [row["text"] for row in rows]
    return {"source": source, "text": " ".join(texts), "n_sentences": len(rows),
            "n_words": int(lengths.sum()), "target_tokens": float(np.average(labels, weights=lengths)),
            "target_uniform": float(labels.mean()),
            "target_emotion": float(np.average(labels, weights=lengths * (.1 + np.abs(labels - .5)))),
            "label_std": float(labels.std())}


def features(texts, lexicon):
    frame = pd.DataFrame({"english": texts, "text": texts})
    blocks = extract_blocks(frame, lexicon, BLOCKS)
    return np.column_stack([blocks[name] for name in BLOCKS]), portable_features(blocks)


def ridge_fit(x, y, alpha=10, sample_weight=None):
    model = Ridge(alpha=alpha)
    model.fit(x, y, sample_weight=sample_weight)
    return model


def scaled(source, target, evaluation):
    scaler = StandardScaler().fit(source)
    return scaler.transform(source), scaler.transform(target), scaler.transform(evaluation)


def coral(source, target, evaluation):
    """Map source covariance to unlabeled target covariance, regularized."""
    center_source, center_target = source.mean(axis=0), target.mean(axis=0)
    regularizer = .05
    cs = np.cov(source, rowvar=False) + regularizer * np.eye(source.shape[1])
    ct = np.cov(target, rowvar=False) + regularizer * np.eye(target.shape[1])
    transform = fractional_matrix_power(cs, -.5) @ fractional_matrix_power(ct, .5)
    mapped = (source - center_source) @ np.real(transform) + center_target
    return mapped, evaluation


def importance_weights(source, target):
    x = np.vstack([source, target])
    labels = np.r_[np.zeros(len(source)), np.ones(len(target))]
    train, validation = train_test_split(np.arange(len(labels)), test_size=.25,
                                         random_state=2026, stratify=labels)
    diagnostic = LogisticRegression(C=.1, max_iter=300).fit(x[train], labels[train])
    domain_auc = float(roc_auc_score(labels[validation],
                                     diagnostic.predict_proba(x[validation])[:, 1]))
    classifier = LogisticRegression(C=.1, max_iter=300).fit(x, labels)
    probability = np.clip(classifier.predict_proba(source)[:, 1], .02, .98)
    weights = probability / (1 - probability) * len(source) / len(target)
    return np.clip(weights, .1, 10), domain_auc


def encoded_mlp(source, target, evaluation, masked=False):
    rng = np.random.default_rng(2026)
    all_x = np.vstack([source, target])
    noisy = all_x.copy()
    if masked:
        noisy[rng.random(noisy.shape) < .25] = 0
    else:
        noisy += rng.normal(0, .15, noisy.shape)
    model = MLPRegressor(hidden_layer_sizes=(20,), alpha=10,
                         max_iter=350, random_state=2026, early_stopping=True)
    model.fit(noisy, all_x)
    def encode(x):
        return np.maximum(0, x @ model.coefs_[0] + model.intercepts_[0])
    return encode(source), encode(evaluation)


def adversarial_predict(source, labels, target, evaluation):
    """Small from-scratch gradient-reversal regressor with a domain head."""
    rng = np.random.default_rng(2026)
    width = source.shape[1]
    weights = {
        "encoder": np.eye(width) + rng.normal(0, .01, (width, width)),
        "encoder_bias": np.zeros(width),
        "regressor": rng.normal(0, .01, width),
        "regressor_bias": np.array(float(np.mean(labels))),
        "domain": rng.normal(0, .01, width),
        "domain_bias": np.array(0.0),
    }
    first = {key: np.zeros_like(value) for key, value in weights.items()}
    second = {key: np.zeros_like(value) for key, value in weights.items()}
    all_x = np.vstack([source, target])
    domain_labels = np.r_[np.zeros(len(source)), np.ones(len(target))]
    n_source, n_all = len(source), len(all_x)
    for epoch in range(1, 301):
        hidden = np.tanh(all_x @ weights["encoder"] + weights["encoder_bias"])
        prediction = hidden[:n_source] @ weights["regressor"] + weights["regressor_bias"]
        domain_prediction = expit(hidden @ weights["domain"] + weights["domain_bias"])
        reg_error = (prediction - labels) / n_source
        domain_error = (domain_prediction - domain_labels) / n_all
        reg_hidden = np.zeros_like(hidden)
        reg_hidden[:n_source] = reg_error[:, None] * weights["regressor"][None, :]
        domain_hidden = domain_error[:, None] * weights["domain"][None, :]
        reverse = .05
        encoder_error = (reg_hidden - reverse * domain_hidden) * (1 - hidden ** 2)
        gradients = {
            "encoder": all_x.T @ encoder_error,
            "encoder_bias": encoder_error.sum(axis=0),
            "regressor": hidden[:n_source].T @ reg_error,
            "regressor_bias": np.array(reg_error.sum()),
            "domain": hidden.T @ domain_error,
            "domain_bias": np.array(domain_error.sum()),
        }
        for key, gradient in gradients.items():
            first[key] = .9 * first[key] + .1 * gradient
            second[key] = .999 * second[key] + .001 * gradient ** 2
            corrected_first = first[key] / (1 - .9 ** epoch)
            corrected_second = second[key] / (1 - .999 ** epoch)
            weights[key] -= .01 * corrected_first / (np.sqrt(corrected_second) + 1e-8)
    hidden = np.tanh(evaluation @ weights["encoder"] + weights["encoder_bias"])
    return hidden @ weights["regressor"] + weights["regressor_bias"]


def adapt_models(source_x, source_y, target_unlabeled, evaluation):
    xs, xt, xe = scaled(source_x, target_unlabeled, evaluation)
    base = ridge_fit(xs, source_y)
    result = {"source_only": base.predict(xe)}
    mapped, _ = coral(xs, xt, xe)
    result["coral"] = ridge_fit(mapped, source_y).predict(xe)
    weights, domain_auc = importance_weights(xs, xt)
    result["density_ratio"] = ridge_fit(xs, source_y, sample_weight=weights).predict(xe)
    for name, masked in (("denoising_autoencoder", False), ("masked_feature_model", True)):
        es, ee = encoded_mlp(xs, xt, xe, masked)
        result[name] = ridge_fit(es, source_y).predict(ee)
    result["domain_adversarial"] = adversarial_predict(xs, source_y, xt, xe)
    pseudo = base.predict(xt)
    merged_x = np.vstack([xs, xt])
    merged_y = np.r_[source_y, pseudo]
    merged_weights = np.r_[np.ones(len(xs)), np.full(len(xt), .2)]
    result["self_training"] = ridge_fit(merged_x, merged_y, sample_weight=merged_weights).predict(xe)
    return result, domain_auc


def challenge_distribution_audit():
    """Unlabeled training rows only; Italian data are never used as labels."""
    names = ["nrc_V_mean", "nrc_V_std", "nrc_V_q10", "nrc_V_q90",
             "ctx_valence_abs_adjacent_change", "log_n_words"]
    samples = []
    for chunk in pd.read_csv(ROOT / "data/x_train_final.csv",
                             usecols=["source", *names], chunksize=50000):
        for _, part in chunk.groupby("source"):
            samples.append(part.sample(n=min(100, len(part)), random_state=2026))
    train = pd.concat(samples, ignore_index=True)
    italy = []
    for chunk in pd.read_csv(ROOT / "data/x_Italia.csv", usecols=names, chunksize=50000):
        italy.append(chunk.sample(n=min(100, len(chunk)), random_state=2026))
    italy = pd.concat(italy, ignore_index=True)
    result = {}
    for source, part in train.groupby("source"):
        result[source] = {"n_sample": len(part),
                          "feature_means": {name: float(part[name].mean()) for name in names}}
    result["italy_unlabeled"] = {"n_sample": len(italy),
                                 "feature_means": {name: float(italy[name].mean()) for name in names}}
    result["note"] = "Distribution diagnostics only; no test rows or Italian labels."
    return result


def grouped_ci(y, first, second, groups, repeats=500):
    rng = np.random.default_rng(2026)
    unique = np.unique(groups)
    positions = [np.flatnonzero(groups == group) for group in unique]
    differences = []
    for _ in range(repeats):
        sample = rng.integers(0, len(unique), len(unique))
        take = np.concatenate([positions[i] for i in sample])
        if np.std(y[take]) > 0 and np.std(first[take]) > 0 and np.std(second[take]) > 0:
            differences.append(np.corrcoef(y[take], first[take])[0, 1] -
                               np.corrcoef(y[take], second[take])[0, 1])
    return [float(x) for x in np.quantile(differences, [.025, .975])]


def run(lexicon_path):
    lexicon = load_lexicon(lexicon_path)
    sentences = source_sentences()
    sources = sentences.document.drop_duplicates().to_numpy()
    train_sources, test_sources = next(GroupShuffleSplit(n_splits=1, test_size=.25,
                                                         random_state=2026).split(sources, groups=sources))
    train_set, test_set = set(sources[train_sources]), set(sources[test_sources])
    assert not train_set & test_set
    synthetic_train = make_documents(sentences[sentences.document.isin(train_set)], augment=True)
    synthetic_test = make_documents(sentences[sentences.document.isin(test_set)])
    sx, _ = features([d["text"] for d in synthetic_train], lexicon)
    ex, _ = features([d["text"] for d in synthetic_test], lexicon)
    scale = StandardScaler().fit(sx)
    sx_scaled, ex_scaled = scale.transform(sx), scale.transform(ex)
    synthetic = {}
    fitted = {}
    for weighting in ("tokens", "uniform", "emotion"):
        label = f"target_{weighting}"
        y = np.array([d[label] for d in synthetic_train])
        truth = np.array([d[label] for d in synthetic_test])
        ridge = ridge_fit(sx_scaled, y)
        nonlinear = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=9,
                                                   min_samples_leaf=25, l2_regularization=5,
                                                   learning_rate=.04, random_state=2026).fit(sx, y)
        synthetic[weighting] = {
            "nrc_mean": score(truth, ex[:, FEATURES.index("nrc_V_mean")]),
            "ridge": score(truth, ridge.predict(ex_scaled)),
            "nonlinear": score(truth, nonlinear.predict(ex)),
            "whole_vs_chunk_target_mean_absolute_gap": float(np.mean(np.abs(
                ex[:, FEATURES.index("nrc_V_mean")] - truth))),
        }
        fitted[weighting] = (ridge, nonlinear)
    print("synthetic holdout done", flush=True)

    clips = load_rated_clips()
    cx, portable = features(clips.english.tolist(), lexicon)
    groups = clips.group.to_numpy()
    y = clips.valence.to_numpy()
    prior = load_emobank().valence
    prior_mean, prior_std = float(prior.mean()), float(prior.std(ddof=0))
    result = {}
    for language in ("en", "fr"):
        local = np.flatnonzero(clips.language.to_numpy() == language)
        local_groups = groups[local]
        local_y = y[local]
        prediction = {name: np.full(len(local), np.nan) for name in (
            "nrc_mean", "v7_proxy", "v8_proxy", "synthetic_tokens_ridge",
            "synthetic_tokens_nonlinear", "v8_plus_synthetic", "v8_plus_portable_text",
            "source_only", "coral",
            "density_ratio", "denoising_autoencoder", "masked_feature_model",
            "self_training", "domain_adversarial")}
        domain_auc = []
        for fold, (tr, te) in enumerate(GroupKFold(5).split(local, groups=local_groups)):
            train, test = local[tr], local[te]
            from felix_work.scripts.domain_transfer import make_features
            kind = "both" if language == "en" else "word"
            x_text, _, e_text = make_features(clips.iloc[train].text,
                                               clips.iloc[test].text,
                                               clips.iloc[test].text, kind)
            text_model = Ridge(alpha=.1, solver="lsqr").fit(x_text, y[train])
            text_train = text_model.predict(x_text)
            text_test = text_model.predict(e_text)
            lexical_train = cx[train, FEATURES.index("nrc_V_mean")]
            lexical = cx[test, FEATURES.index("nrc_V_mean")]
            raw_train = blend_ranks(lexical_train, text_train, SHARES[language]["valence"])
            raw = blend_ranks(lexical, text_test, SHARES[language]["valence"])
            v7 = np.clip(prior_mean + prior_std * (raw - raw_train.mean()) / raw_train.std(), 0, 1)
            prediction["nrc_mean"][te] = lexical
            prediction["v7_proxy"][te] = v7
            if language == "en":
                numeric_scale = StandardScaler().fit(cx[train])
                xt = np.clip(numeric_scale.transform(cx[train]), -5, 5) / np.sqrt(cx.shape[1])
                xe = np.clip(numeric_scale.transform(cx[test]), -5, 5) / np.sqrt(cx.shape[1])
                from scipy.sparse import csr_matrix, hstack
                enhanced = Ridge(alpha=.1, solver="lsqr").fit(
                    hstack([x_text, csr_matrix(xt)]), y[train]).predict(
                        hstack([e_text, csr_matrix(xe)]))
                v8 = blend_ranks(v7, enhanced, .25)
            else:
                v8 = v7
            prediction["v8_proxy"][te] = v8
            portable_scale = StandardScaler().fit(portable[train])
            portable_train = np.clip(portable_scale.transform(portable[train]), -5, 5)
            portable_test = np.clip(portable_scale.transform(portable[test]), -5, 5)
            factor = .5 / np.sqrt(portable.shape[1])
            from scipy.sparse import csr_matrix, hstack
            portable_text = Ridge(alpha=.1, solver="lsqr").fit(
                hstack([x_text, csr_matrix(portable_train * factor)]), y[train]).predict(
                    hstack([e_text, csr_matrix(portable_test * factor)]))
            prediction["v8_plus_portable_text"][te] = blend_ranks(v8, portable_text, .25)
            sr, sn = fitted["tokens"]
            synthetic_ridge = sr.predict(scale.transform(cx[test]))
            synthetic_nonlinear = sn.predict(cx[test])
            prediction["synthetic_tokens_ridge"][te] = synthetic_ridge
            prediction["synthetic_tokens_nonlinear"][te] = synthetic_nonlinear
            blended = blend_ranks(v8, synthetic_nonlinear, .25)
            prediction["v8_plus_synthetic"][te] = blended
            adapted, auc = adapt_models(sx[:, :len(FEATURES)],
                                             np.array([d["target_tokens"] for d in synthetic_train]),
                                             cx[train, :len(FEATURES)], cx[test, :len(FEATURES)])
            domain_auc.append(auc)
            for name, values in adapted.items():
                prediction[name][te] = values
            print(language, "fold", fold + 1, "done", flush=True)
        outcome = {name: score(local_y, values) for name, values in prediction.items()}
        for name, values in prediction.items():
            outcome[name]["pearson_delta_vs_v8"] = outcome[name]["pearson"] - outcome["v8_proxy"]["pearson"]
            outcome[name]["pearson_delta_ci95"] = grouped_ci(local_y, values,
                                                              prediction["v8_proxy"], local_groups)
            outcome[name]["residual_correlation_with_v8"] = float(np.corrcoef(
                local_y - values, local_y - prediction["v8_proxy"])[0, 1])
        median_length = float(np.median(clips.iloc[local].english.str.len()))
        by_length = {}
        for name, mask in (("short", clips.iloc[local].english.str.len().to_numpy() <= median_length),
                           ("long", clips.iloc[local].english.str.len().to_numpy() > median_length)):
            by_length[name] = {method: score(local_y[mask], prediction[method][mask])
                               for method in ("v7_proxy", "v8_proxy", "v8_plus_synthetic",
                                              "v8_plus_portable_text")}
        result[language] = {"n": len(local), "n_dates": len(np.unique(local_groups)),
                            "domain_classifier_heldout_auc": float(np.mean(domain_auc)),
                            "metrics": outcome, "by_length": by_length}
    return {"scope": "Valence only. No submission or Arousal modification.",
            "target_warning": "Synthetic weighted human ratings and Canadian clip ratings are not competition labels.",
            "rule_warning": "No challenge test data used for adaptation; training data only for distribution audit.",
            "synthetic": {"train": len(synthetic_train), "heldout": len(synthetic_test),
                          "heldout_original_documents": len(test_set), "metrics": synthetic},
            "canadian_grouped_cv": result,
            "unlabeled_distribution_audit": challenge_distribution_audit()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/valence_mechanism_study/metrics.json")
    args = parser.parse_args()
    report = run(args.lexicon_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
