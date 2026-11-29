"""Valence-only, grouped external-label ablations; never writes a submission.

The Canadian labels are independent of the challenge. Text and numeric feature
extractors are fitted only on each training fold. NRC's lexicon must be obtained
separately from its official site and is not copied into the repository.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from felix_work.scripts.domain_transfer import make_features
from felix_work.scripts.evaluate_nrc_reference import TOKENS
from felix_work.scripts.make_domain_submission import SHARES, blend_ranks
from felix_work.scripts.portable_vad_probe import FEATURES, extract_features, load_lexicon, load_rated_clips
from felix_work.scripts.train_transfer import ROOT, ccc, group_split, load_emobank


NEGATIONS = {"not", "no", "never", "neither", "nor", "without", "cannot", "can't", "don't", "didn't", "isn't"}
INTENSIFIERS = {"very", "extremely", "strongly", "really", "highly", "deeply", "utterly", "absolutely", "particularly"}
CONTRAST = {"but", "however", "although", "though", "yet", "nevertheless", "whereas"}
POLITICAL_CUES = {
    "confrontation": {"attack", "accuse", "blame", "failure", "wrong", "shame", "criticize", "oppose", "condemn"},
    "agreement": {"agree", "support", "welcome", "thank", "cooperate", "appreciate", "commend", "applaud"},
    "government": {"government", "minister", "bill", "parliament", "policy", "budget", "law", "committee"},
    "economy": {"economy", "jobs", "tax", "business", "inflation", "income", "trade", "growth"},
    "welfare": {"health", "education", "housing", "family", "children", "poverty", "care", "school"},
    "procedure": {"chair", "speaker", "motion", "amendment", "order", "vote", "debate", "session"},
}
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
BLOCKS = ("nrc", "context", "chunk_uniform", "chunk_tokens", "chunk_emotion", "political", "length")
PORTABLE_CONTEXT = (
    "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean",
    "ctx_intensifier_scope_hit_fraction", "ctx_intensifier_scope_magnitude_mean",
    "ctx_valence_abs_adjacent_change", "ctx_emotional_run_max", "ctx_emotional_run_mean",
)
PORTABLE_NAMES = (*FEATURES, *PORTABLE_CONTEXT, "log_n_words")
EXPERIMENTS = {
    "text": (),
    "text+nrc": ("nrc",),
    "text+context": ("context",),
    "text+chunk_uniform": ("chunk_uniform",),
    "text+chunk_tokens": ("chunk_tokens",),
    "text+chunk_emotion": ("chunk_emotion",),
    "text+political": ("political",),
    "text+all": ("nrc", "context", "chunk_tokens", "political", "length"),
}


def score(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    pearson = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-12 else 0.0
    rank = float(spearmanr(y, p).statistic) if np.std(p) > 1e-12 else 0.0
    return {"n": len(y), "pearson": pearson, "spearman": rank,
            "ccc": ccc(y, p), "optimally_affine_calibrated_ccc": max(0.0, pearson),
            "pred_mean": float(np.mean(p)), "pred_std": float(np.std(p)),
            "truth_mean": float(np.mean(y)), "truth_std": float(np.std(y))}


def word_values(text, lexicon):
    words = TOKENS.findall(str(text).lower())
    values = np.array([lexicon.get(word, (np.nan, np.nan, np.nan))[0] for word in words])
    return words, values


def context_features(words, values):
    hits = np.isfinite(values)
    v = values[hits]
    if len(v) == 0:
        empty = np.zeros(16)
        empty[[1, 6]] = .5
        return empty
    scope = np.zeros(len(words), dtype=bool)
    intense = np.zeros(len(words), dtype=bool)
    after_contrast = np.zeros(len(words), dtype=bool)
    for i, word in enumerate(words):
        if word in NEGATIONS:
            scope[i + 1:i + 5] = True
        if word in INTENSIFIERS:
            intense[i + 1:i + 4] = True
        if word in CONTRAST:
            after_contrast[i + 1:i + 12] = True
    scope_hits = values[scope & hits]
    intense_hits = values[intense & hits]
    contrast_hits = values[after_contrast & hits]
    signs = np.sign(v - 0.5)
    emotional = np.abs(v - 0.5) > 0.1
    runs = []
    current = 0
    for mark in emotional:
        if mark:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    adjacent = np.diff(v)
    edge_width = max(1, len(v) // 3)
    return np.array([
        len(scope_hits) / len(v), float(np.mean(scope_hits)) if len(scope_hits) else 0.5,
        float(np.mean(scope_hits < .5)) if len(scope_hits) else 0,
        len(intense_hits) / len(v), float(np.mean(np.abs(intense_hits - .5))) if len(intense_hits) else 0,
        len(contrast_hits) / len(v), float(np.mean(contrast_hits)) if len(contrast_hits) else 0.5,
        float(np.mean(np.abs(adjacent))) if len(adjacent) else 0,
        float(np.mean(signs[1:] != signs[:-1])) if len(signs) > 1 else 0,
        float(np.mean((signs[1:] < 0) & (signs[:-1] > 0))) if len(signs) > 1 else 0,
        float(np.mean((signs[1:] > 0) & (signs[:-1] < 0))) if len(signs) > 1 else 0,
        max(runs, default=0), float(np.mean(runs)) if runs else 0,
        float(np.mean(v[:edge_width]) - np.mean(v[-edge_width:])) if len(v) > 1 else 0,
        float(np.mean(v < .4) * np.mean(v > .6)),
        float(np.mean(v < .4) - np.mean(v > .6)),
    ])


def chunk_features(text, lexicon, weighting):
    chunks = [part for part in SENTENCES.split(str(text)) if part.strip()]
    if not chunks:
        chunks = [""]
    means, lengths, strength = [], [], []
    for part in chunks:
        words, values = word_values(part, lexicon)
        valid = values[np.isfinite(values)]
        means.append(float(np.mean(valid)) if len(valid) else .5)
        lengths.append(max(len(words), 1))
        strength.append(float(np.mean(np.abs(valid - .5))) if len(valid) else 0)
    means, lengths, strength = map(lambda x: np.asarray(x, float), (means, lengths, strength))
    weights = {"uniform": np.ones(len(means)), "tokens": lengths,
               "emotion": lengths * (0.1 + strength)}[weighting]
    center = float(np.average(means, weights=weights))
    dispersion = float(np.average((means - center) ** 2, weights=weights))
    return np.array([center, dispersion, np.sqrt(dispersion), float(np.min(means)),
                     float(np.max(means)), float(np.average(means < .45, weights=weights)),
                     float(np.average(means > .55, weights=weights)),
                     center * dispersion, float(np.log1p(len(chunks)))])


def political_features(text):
    words = TOKENS.findall(str(text).lower())
    size = max(len(words), 1)
    counts = [sum(word in cues for word in words) / size for cues in POLITICAL_CUES.values()]
    return np.array([*counts, (counts[1] - counts[0]),
                     str(text).count("?") / size, str(text).count("!") / size])


def extract_blocks(frame, lexicon, selected=BLOCKS):
    values = {name: [] for name in selected}
    for row in frame.itertuples(index=False):
        english = str(row.english)
        words, valence = word_values(english, lexicon)
        if "nrc" in values:
            values["nrc"].append(extract_features(english, lexicon))
        if "context" in values:
            values["context"].append(context_features(words, valence))
        for kind in ("uniform", "tokens", "emotion"):
            if f"chunk_{kind}" in values:
                values[f"chunk_{kind}"].append(chunk_features(english, lexicon, kind))
        if "political" in values:
            values["political"].append(political_features(row.text))
        if "length" in values:
            values["length"].append([np.log1p(len(words)), np.log1p(len(SENTENCES.split(english)))])
    return {name: np.asarray(rows, float) for name, rows in values.items()}


def portable_features(blocks):
    nrc, context, length = blocks["nrc"], blocks["context"], blocks["length"]
    core = np.column_stack([
        nrc, context[:, [0, 1, 3, 4, 7, 11, 12]], length[:, 0],
    ])
    return portable_interactions(core)


def portable_interactions(core):
    index = {name: pos for pos, name in enumerate(PORTABLE_NAMES)}
    mean = core[:, index["nrc_V_mean"]]
    std = core[:, index["nrc_V_std"]]
    q10 = core[:, index["nrc_V_q10"]]
    q90 = core[:, index["nrc_V_q90"]]
    length = core[:, index["log_n_words"]]
    scope_fraction = core[:, index["ctx_negation_scope_hit_fraction"]]
    scope_valence = core[:, index["ctx_negation_scope_valence_mean"]]
    interactions = np.column_stack([
        std ** 2, mean * std, q90 - q10, mean * length,
        std * length, scope_fraction * (1 - 2 * scope_valence),
    ])
    return np.column_stack([core, interactions])


def numeric_matrix(blocks, names, train, test):
    if not names:
        return None, None
    train_parts, test_parts = [], []
    for name in names:
        x = blocks[name]
        scaler = StandardScaler().fit(x[train])
        factor = 0.5 / np.sqrt(x.shape[1])
        train_parts.append(np.clip(scaler.transform(x[train]), -5, 5) * factor)
        test_parts.append(np.clip(scaler.transform(x[test]), -5, 5) * factor)
    return np.hstack(train_parts), np.hstack(test_parts)


def add_numeric(text, numeric):
    return hstack([text, csr_matrix(numeric)], format="csr") if numeric is not None else text


def grouped_bootstrap(y, base, candidate, groups, repetitions=1000):
    rng = np.random.default_rng(2026)
    unique = np.unique(groups)
    positions = [np.flatnonzero(groups == group) for group in unique]
    differences = []
    for _ in range(repetitions):
        take = np.concatenate([positions[i] for i in rng.integers(0, len(unique), len(unique))])
        differences.append(ccc(y[take], candidate[take]) - ccc(y[take], base[take]))
    return [float(x) for x in np.quantile(differences, [.025, .975])]


def grouped_pearson_bootstrap(y, base, candidate, groups, repetitions=1000):
    rng = np.random.default_rng(2027)
    unique = np.unique(groups)
    positions = [np.flatnonzero(groups == group) for group in unique]
    differences = []
    for _ in range(repetitions):
        take = np.concatenate([positions[i] for i in rng.integers(0, len(unique), len(unique))])
        differences.append(score(y[take], candidate[take])["pearson"] -
                           score(y[take], base[take])["pearson"])
    return [float(x) for x in np.quantile(differences, [.025, .975])]


def cv_language(frame, blocks, language):
    local = np.flatnonzero(frame.language.to_numpy() == language)
    y = frame.valence.to_numpy()
    predictions = {name: np.full(len(local), np.nan) for name in
                   (*EXPERIMENTS, "residual", "short_long", "v3_proxy",
                    "portable_ridge", "portable_hgb")}
    group = frame.iloc[local].group.to_numpy()
    kind = "both" if language == "en" else "word"
    portable = portable_features(blocks)
    for fold, (tr, te) in enumerate(GroupKFold(5).split(local, groups=group)):
        train, test = local[tr], local[te]
        xt, _, xv = make_features(frame.iloc[train].text, frame.iloc[test].text,
                                  frame.iloc[test].text, kind)
        base_model = Ridge(alpha=.1, solver="lsqr").fit(xt, y[train])
        base_test = base_model.predict(xv)
        predictions["text"][te] = base_test
        lexical = blocks["nrc"][test, FEATURES.index("nrc_V_mean")]
        predictions["v3_proxy"][te] = blend_ranks(
            lexical, base_test, SHARES[language]["valence"])
        numeric_scaler = StandardScaler().fit(portable[train])
        pt = np.clip(numeric_scaler.transform(portable[train]), -5, 5)
        pv = np.clip(numeric_scaler.transform(portable[test]), -5, 5)
        for name, estimator in (
            ("portable_ridge", Ridge(alpha=100)),
            ("portable_hgb", HistGradientBoostingRegressor(
                max_iter=120, max_leaf_nodes=7, min_samples_leaf=20,
                l2_regularization=5, learning_rate=.035, random_state=2026)),
        ):
            trained = estimator.fit(pt, y[train])
            predictions[name][te] = blend_ranks(
                predictions["v3_proxy"][te], trained.predict(pv), .25)
        for name, selected in EXPERIMENTS.items():
            if name == "text":
                continue
            nt, nv = numeric_matrix(blocks, selected, train, test)
            model = Ridge(alpha=.1, solver="lsqr").fit(add_numeric(xt, nt), y[train])
            predictions[name][te] = model.predict(add_numeric(xv, nv))

        selected = ("nrc", "context", "chunk_tokens", "political", "length")
        oof = np.full(len(train), np.nan)
        for a, b in GroupKFold(3).split(train, groups=frame.iloc[train].group):
            x_a, _, x_b = make_features(frame.iloc[train[a]].text,
                                        frame.iloc[train[b]].text,
                                        frame.iloc[train[b]].text, kind)
            oof[b] = Ridge(alpha=.1, solver="lsqr").fit(x_a, y[train[a]]).predict(x_b)
        assert np.isfinite(oof).all()
        nt, nv = numeric_matrix(blocks, selected, train, test)
        residual = y[train] - oof
        correction = Ridge(alpha=10).fit(nt, residual)
        predictions["residual"][te] = base_test + .25 * correction.predict(nv)
        lengths = blocks["length"][train, 0]
        threshold = np.median(lengths)
        specialists = {}
        for long in (False, True):
            members = lengths > threshold if long else lengths <= threshold
            specialists[long] = Ridge(alpha=10).fit(nt[members], residual[members])
        is_long = blocks["length"][test, 0] > threshold
        predicted_residual = np.where(is_long, specialists[True].predict(nv),
                                      specialists[False].predict(nv))
        predictions["short_long"][te] = base_test + .25 * predicted_residual
        print(language, "fold", fold + 1, "done", flush=True)
    emobank = load_emobank()
    prior_mean, prior_std = float(emobank.valence.mean()), float(emobank.valence.std(ddof=0))
    for name in ("v3_proxy", "text+all", "portable_ridge", "portable_hgb"):
        raw = predictions[name]
        predictions[name + "_v7_scale"] = np.clip(
            prior_mean + prior_std * (raw - raw.mean()) / raw.std(), 0, 1)
    predictions["text_all_blend_25"] = blend_ranks(
        predictions["v3_proxy_v7_scale"], predictions["text+all_v7_scale"], .25)
    truth = y[local]
    proxy = predictions["v3_proxy_v7_scale"]
    result = {}
    for name, pred in predictions.items():
        assert np.isfinite(pred).all()
        result[name] = {**score(truth, pred),
                        "delta_ccc_vs_text": float(ccc(truth, pred) - ccc(truth, predictions["text"])),
                        "delta_ccc_group_bootstrap_ci95": grouped_bootstrap(
                            truth, predictions["text"], pred, group) if name != "text" else [0, 0],
                        "delta_pearson_vs_v7_proxy": float(score(truth, pred)["pearson"] -
                                                           score(truth, proxy)["pearson"]),
                        "delta_pearson_proxy_group_ci95": grouped_pearson_bootstrap(
                            truth, proxy, pred, group) if name != "v3_proxy_v7_scale" else [0, 0]}
    return result


def v7_analogue(lexicon):
    """On held-out clips, approximate v3 using NRC mean + saved text model."""
    saved = json.loads((ROOT / "felix_work/outputs/domain_transfer/metrics.json").read_text())
    frame = load_rated_clips()
    emobank = load_emobank()
    target_mean, target_std = float(emobank.valence.mean()), float(emobank.valence.std(ddof=0))
    output = {}
    for language in ("en", "fr"):
        subset = frame.loc[frame.language.eq(language)].reset_index(drop=True)
        _, _, test = group_split(subset)
        truth = subset.iloc[test].valence.to_numpy()
        old = saved[language]
        assert np.allclose(truth, old["test_labels"]["valence"])
        text_pred = np.asarray(old["selected"]["valence"]["test_predictions"])
        lexical = np.asarray([extract_features(t, lexicon)[FEATURES.index("nrc_V_mean")]
                              for t in subset.iloc[test].english])
        proxy = blend_ranks(lexical, text_pred, SHARES[language]["valence"])
        calibrated = np.clip(target_mean + target_std * (proxy - proxy.mean()) / proxy.std(), 0, 1)
        output[language] = {"n": len(test), "text_component": score(truth, text_pred),
                            "v3_proxy": score(truth, proxy), "v7_style_proxy": score(truth, calibrated)}
    return output


def glove_audit():
    """Conditional variation, not a labeled measure of GloVe usefulness."""
    glove = [f"glove_mean_{i:02d}" for i in range(50)]
    nrc = list(FEATURES)
    parts = []
    for chunk in pd.read_csv(ROOT / "data/x_train_final.csv", usecols=["source", *nrc, *glove],
                             chunksize=20000):
        parts.append(chunk.sample(n=min(len(chunk), 500), random_state=2026))
    frame = pd.concat(parts, ignore_index=True)
    x = frame[nrc].to_numpy(float)
    y = frame[glove].to_numpy(float)
    train, test = train_test_split(np.arange(len(frame)), test_size=.25, random_state=2026,
                                   stratify=frame.source)
    scaler = StandardScaler().fit(x[train])
    model = Ridge(alpha=100).fit(scaler.transform(x[train]), y[train])
    r2 = r2_score(y[test], model.predict(scaler.transform(x[test])), multioutput="raw_values")
    return {"n": len(frame), "mean_r2_glove_from_nrc": float(np.mean(r2)),
            "median_r2_glove_from_nrc": float(np.median(r2)),
            "dimensions_r2_below_0_5": int(np.sum(r2 < .5)),
            "interpretation": "Unexplained GloVe variation is not proof of valence relevance."}


def run(lexicon_path):
    lexicon = load_lexicon(lexicon_path)
    frame = load_rated_clips()
    blocks = extract_blocks(frame, lexicon)
    return {"scope": "Valence only; independent Canadian parliamentary human ratings",
            "nrc_lexicon": "official v2.1, non-redistributed",
            "v7_analogue": v7_analogue(lexicon),
            "grouped_cv": {lang: cv_language(frame, blocks, lang) for lang in ("en", "fr")},
            "glove_unlabeled_audit": glove_audit(),
            "submission_created": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/valence_signal_study/metrics.json")
    args = parser.parse_args()
    result = run(args.lexicon_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
