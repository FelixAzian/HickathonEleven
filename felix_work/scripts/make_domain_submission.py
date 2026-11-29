"""Fit scratch parliamentary text models and create isolated target submissions.

The affine rank blend preserves each source's existing prediction mean and
standard deviation. It is not a calibration to hidden targets.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from felix_work.scripts.domain_transfer import load_parliament
from felix_work.scripts.train_transfer import ROOT, ccc
from src.config import TARGETS
from felix_work.weak_supervision_model import make_submission


SOURCE_LANGUAGE = {
    "assemblee": "fr", "senat": "fr",
    "uk_commons": "en", "us_congress": "en",
}
MODEL_SPECS = {
    "en": {"valence": ("both", 0.1), "arousal": ("both", 0.1)},
    "fr": {"valence": ("word", 0.1), "arousal": ("word", 0.1)},
}
SHARES = {
    "en": {"valence": 0.40, "arousal": 0.35},
    "fr": {"valence": 0.25, "arousal": 0.10},
}
WORD_LIMIT = 40


def chunk_text(text, word_limit=WORD_LIMIT):
    """Keep sentence breaks when possible, splitting oversized sentences."""
    if not isinstance(text, str) or not text.strip():
        return [("", 1)]
    chunks = []
    current = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text.strip()):
        words = sentence.split()
        if not words:
            continue
        if current and len(current) + len(words) > word_limit:
            chunks.append((" ".join(current), len(current)))
            current = []
        while len(words) > word_limit:
            chunks.append((" ".join(words[:word_limit]), word_limit))
            words = words[word_limit:]
        current.extend(words)
    if current:
        chunks.append((" ".join(current), len(current)))
    return chunks or [("", 1)]


def make_vectorizers(text, kinds):
    result = {}
    for kind in kinds:
        spec = ({"analyzer": "word", "ngram_range": (1, 2), "max_features": 50000}
                if kind == "word" else
                {"analyzer": "char", "ngram_range": (3, 5), "max_features": 80000})
        vectorizer = TfidfVectorizer(
            min_df=2, sublinear_tf=True, strip_accents="unicode",
            dtype=np.float64, **spec,
        )
        vectorizer.fit(text)
        result[kind] = vectorizer
    return result


def matrix(vectorizers, text, kind):
    kinds = ("word", "char") if kind == "both" else (kind,)
    return hstack([vectorizers[name].transform(text) for name in kinds], format="csr")


def fit_models(frame, language):
    subset = frame.loc[frame.language.eq(language)]
    kinds = {item for kind, _ in MODEL_SPECS[language].values()
             for item in (("word", "char") if kind == "both" else (kind,))}
    vectorizers = make_vectorizers(subset.text, kinds)
    models = {}
    for target, (kind, alpha) in MODEL_SPECS[language].items():
        models[target] = (kind, Ridge(alpha=alpha, solver="lsqr").fit(
            matrix(vectorizers, subset.text, kind), subset[target],
        ))
    return vectorizers, models


def predict_rows(texts, vectorizers, models, pooling="document"):
    if pooling == "document":
        predictions = np.column_stack([
            model.predict(matrix(vectorizers, texts, kind))
            for target in ("valence", "arousal")
            for kind, model in [models[target]]
        ])
        return predictions, len(texts)
    if pooling != "chunk40":
        raise ValueError("pooling must be document or chunk40")
    chunks, owners, weights = [], [], []
    for row, text in enumerate(texts):
        for chunk, weight in chunk_text(text):
            chunks.append(chunk)
            owners.append(row)
            weights.append(weight)
    owners = np.asarray(owners)
    weights = np.asarray(weights, dtype=float)
    predictions = np.empty((len(texts), 2))
    for col, target in enumerate(("valence", "arousal")):
        kind, model = models[target]
        chunk_pred = model.predict(matrix(vectorizers, chunks, kind))
        predictions[:, col] = np.bincount(
            owners, weights=weights * chunk_pred, minlength=len(texts),
        ) / np.bincount(owners, weights=weights, minlength=len(texts))
    return predictions, len(chunks)


def blend_ranks(base, new, share):
    """Preserve baseline location/scale while adding the new ranking signal."""
    base, new = np.asarray(base, float), np.asarray(new, float)
    if not 0 <= share <= 1 or len(base) != len(new):
        raise ValueError("Invalid blend arguments")
    if share == 0:
        return base.copy()
    base_std, new_std = base.std(), new.std()
    if base_std < 1e-10 or new_std < 1e-10:
        return base.copy()
    mixed = (1 - share) * (base - base.mean()) / base_std
    mixed += share * (new - new.mean()) / new_std
    mixed_std = mixed.std()
    if mixed_std < 1e-10:
        return base.copy()
    return np.clip(base.mean() + base_std * mixed / mixed_std, 0, 1)


def offline_evidence(metrics_path, shares=SHARES, bootstrap_samples=2000):
    """Compare against an EmoBank reference on held-out Canadian English clips."""
    report = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    rng = np.random.default_rng(2026)
    evidence = {
        "comparison": "EmoBank reference, not the challenge NRC baseline",
        "scope": "Canadian parliamentary human text ratings; held-out dates",
        "hidden_target_improvement_proven": False,
        "english": {}, "french": {},
    }
    for target in ("valence", "arousal"):
        english = report["en"]
        y = np.asarray(english["test_labels"][target])
        adapted = np.asarray(english["selected"][target]["test_predictions"])
        reference = np.asarray(english["emobank_reference"][target]["test_predictions"])
        share = shares["en"][target]
        mixed = blend_ranks(reference, adapted, share)
        deltas = np.empty(bootstrap_samples)
        for i in range(bootstrap_samples):
            indices = rng.integers(0, len(y), len(y))
            deltas[i] = ccc(y[indices],
                            blend_ranks(reference[indices], adapted[indices], share))
            deltas[i] -= ccc(y[indices], reference[indices])
        evidence["english"][target] = {
            "n_test": len(y), "share": share,
            "reference_ccc": ccc(y, reference),
            "adapted_ccc": ccc(y, adapted),
            "blend_ccc": ccc(y, mixed),
            "blend_gain_bootstrap_95pct": np.quantile(deltas, [.025, .975]).tolist(),
        }
        french = report["fr"]
        evidence["french"][target] = {
            "n_test": len(french["test_labels"][target]),
            "adapted_ccc": french["selected"][target]["test"]["ccc"],
            "no_independent_french_reference": True,
        }
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "felix_work/outputs/domain_transfer")
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--pooling", choices=("document", "chunk40"),
                        default="document")
    parser.add_argument("--shares-json", type=Path,
                        help="Optional JSON mapping language and target to blend shares")
    parser.add_argument("--evidence-metrics", type=Path,
                        default=ROOT / "felix_work/outputs/domain_transfer/metrics.json")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    shares = SHARES
    if args.shares_json:
        shares = json.loads(args.shares_json.read_text(encoding="utf-8"))
        if set(shares) != set(SHARES) or any(
            set(shares[language]) != set(SHARES[language])
            or any(not isinstance(value, (int, float)) or not 0 <= value <= 1
                   for value in shares[language].values())
            for language in SHARES
        ):
            raise ValueError("Share config must contain en/fr and valence/arousal values in [0, 1]")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = load_parliament()
    x_test = pd.read_csv(ROOT / "data/x_test_final.csv", usecols=["id", "source", "clean_text"])
    base = pd.read_csv(ROOT / "felix_work/outputs/weak_supervision_v1/submission_weak_supervision.csv")
    template = pd.read_csv(ROOT / "data/y_test_sample.csv", nrows=1)
    if set(x_test.source) != set(SOURCE_LANGUAGE):
        raise ValueError("Unknown challenge source")
    if x_test.id.duplicated().any() or base.id.duplicated().any():
        raise ValueError("Duplicate ID")
    if list(x_test.id) != list(base.id):
        raise ValueError("Baseline and test order differ")
    if list(template.columns) != ["id", *TARGETS]:
        raise ValueError("Submission template columns differ")
    new = np.full((len(x_test), 2), np.nan)
    diagnostic = {"models": MODEL_SPECS, "shares": shares,
                  "pooling": args.pooling, "word_limit": WORD_LIMIT,
                  "source": {}}
    for language in ("en", "fr"):
        vectorizers, models = fit_models(train, language)
        for source in (s for s, lang in SOURCE_LANGUAGE.items() if lang == language):
            positions = np.flatnonzero(x_test.source.to_numpy() == source)
            chunk_count = 0
            for start in range(0, len(positions), args.batch_size):
                batch = positions[start:start + args.batch_size]
                pred, count = predict_rows(
                    x_test.iloc[batch].clean_text.fillna("").tolist(),
                    vectorizers, models, args.pooling,
                )
                new[batch] = pred
                chunk_count += count
            diagnostic["source"][source] = {
                "rows": len(positions), "chunks": chunk_count,
                "raw_mean": new[positions].mean(axis=0).tolist(),
                "raw_std": new[positions].std(axis=0).tolist(),
            }
            print(source, len(positions), "rows", chunk_count, "chunks", flush=True)
    if not np.isfinite(new).all():
        raise ValueError("Non-finite transferred predictions")
    old = base[list(TARGETS)].to_numpy()
    blended = old.copy()
    for source, language in SOURCE_LANGUAGE.items():
        positions = np.flatnonzero(x_test.source.to_numpy() == source)
        for col, target in enumerate(("valence", "arousal")):
            blended[positions, col] = blend_ranks(
                old[positions, col], new[positions, col], shares[language][target],
            )
    for col, target in enumerate(("valence", "arousal")):
        result = old.copy()
        result[:, col] = blended[:, col]
        submission = make_submission(x_test.id, result, base[["id", *TARGETS]])
        path = args.output_dir / f"submission_domain_{target}.csv"
        submission.to_csv(path, index=False, float_format="%.9f")
        print(path, flush=True)
    combined = make_submission(x_test.id, blended, base[["id", *TARGETS]])
    combined_path = args.output_dir / "submission_domain_combined.csv"
    combined.to_csv(combined_path, index=False, float_format="%.9f")
    print(combined_path, flush=True)
    diagnostic["baseline_stats"] = {target: {"mean": float(old[:, col].mean()),
                                             "std": float(old[:, col].std())}
                                    for col, target in enumerate(("valence", "arousal"))}
    (args.output_dir / "submission_audit.json").write_text(
        json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8",
    )
    (args.output_dir / "offline_evidence.json").write_text(
        json.dumps(offline_evidence(args.evidence_metrics, shares), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
