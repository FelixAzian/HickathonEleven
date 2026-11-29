"""Valence multi-view audit on challenge TRAIN and independent Canadian ratings.

No challenge test data, pretrained model, hidden label, or submission is used.
The challenge and Canadian private views are different coordinate systems: the
Canadian missing-view experiment is a simulation, not a deployable imputer.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import CCA, PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

from felix_work.scripts.portable_vad_probe import load_lexicon, load_rated_clips
from felix_work.scripts.train_transfer import ROOT, ccc
from felix_work.scripts.valence_distillation_study import fit_student, teacher_oof
from felix_work.scripts.valence_mechanism_study import grouped_ci, score
from felix_work.scripts.valence_signal_study import BLOCKS, PORTABLE_NAMES, extract_blocks, portable_features


META = {"id", "clean_text", "date", "source"}
SEED = 20261129


def family(name):
    if name.startswith("glove_"):
        return "glove"
    if name.startswith("nrc_"):
        return "nrc"
    if name.startswith("ctx_"):
        return "context"
    if name.startswith("native_"):
        return "native_cues"
    if name.startswith("en_"):
        return "english_cues"
    return "structural"


def feature_inventory(path):
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    numeric = [name for name in columns if name not in META]
    shared = list(PORTABLE_NAMES)
    if len(numeric) != 214 or not set(shared) <= set(numeric):
        raise ValueError("Unexpected competition training schema")
    private = [name for name in numeric if name not in shared]
    families = {}
    for name in private:
        families.setdefault(family(name), []).append(name)
    reasons = {
        "glove": "Exact 50D pretrained checkpoint and tokenizer are unavailable; pretrained models are prohibited.",
        "nrc": "Same lexicon is available, but exact competition tokenization, translation and missing-token rules are not verified for these extra statistics.",
        "context": "Exact cue lists, translation, punctuation scope and tokenizer are unavailable; local approximations are not coordinate-equivalent.",
        "native_cues": "Original-language cue dictionaries and cleaning/tokenization are unavailable, including language-specific stage directions.",
        "english_cues": "Translation pipeline and exact English cue dictionaries/tokenization are unavailable.",
        "structural": "Competition cleaning, sentence splitting and tokenization are unavailable; approximate substitutes are not proven compatible.",
    }
    return {"numeric_count": len(numeric), "candidate_shared_count": len(shared),
            "candidate_shared_names": shared, "private_count": len(private),
            "private_families": {key: {"count": len(names), "names": names,
                                       "reason": reasons[key]} for key, names in families.items()},
            "compatibility_warning": "Shared means approximately reproducible; exact extractor equivalence is not proven."}


def challenge_sample(path, columns, fraction=.01):
    selected = ["source", *columns]
    types = {name: "float32" for name in columns}
    rng = np.random.default_rng(SEED)
    pieces = []
    for chunk in pd.read_csv(path, usecols=selected, dtype=types, chunksize=40000):
        take = rng.random(len(chunk)) < fraction
        if np.any(take):
            pieces.append(chunk.loc[take, selected])
    sample = pd.concat(pieces, ignore_index=True)
    if sample[columns].isna().any().any():
        sample[columns] = sample[columns].fillna(sample[columns].median())
    return sample


def standardized(train, test):
    scaler = StandardScaler().fit(train)
    return np.clip(scaler.transform(train), -5, 5), np.clip(scaler.transform(test), -5, 5)


def grouped_ccc_ci(y, candidate, baseline, groups, repeats=1000):
    rng = np.random.default_rng(SEED)
    unique = np.unique(groups)
    positions = [np.flatnonzero(groups == group) for group in unique]
    differences = []
    for _ in range(repeats):
        draw = rng.integers(0, len(unique), len(unique))
        take = np.concatenate([positions[i] for i in draw])
        differences.append(ccc(y[take], candidate[take]) - ccc(y[take], baseline[take]))
    return [float(value) for value in np.quantile(differences, [.025, .975])]


def reconstruction_metrics(actual, predicted, names):
    scores = r2_score(actual, predicted, multioutput="raw_values")
    return {"mean_r2": float(np.mean(scores)), "median_r2": float(np.median(scores)),
            "fraction_r2_above_0_5": float(np.mean(scores > .5)),
            "per_feature_r2": dict(zip(names, map(float, scores)))}


def pooled_r2(actual, predicted):
    centered = actual - np.mean(actual, axis=0)
    denominator = np.sum(centered ** 2)
    return float(1 - np.sum((actual - predicted) ** 2) / denominator) if denominator > 0 else float("nan")


def contrastive_projection(shared, private, rank=8, steps=160, batch=96):
    """Linear two-view InfoNCE trained from scratch; returns the shared map."""
    rng = np.random.default_rng(SEED)
    a = rng.normal(0, .05, (shared.shape[1], rank))
    b = rng.normal(0, .05, (private.shape[1], rank))
    ma, va = np.zeros_like(a), np.zeros_like(a)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for step in range(1, steps + 1):
        idx = rng.choice(len(shared), min(batch, len(shared)), replace=False)
        xs, xp = shared[idx], private[idx]
        u0, v0 = xs @ a, xp @ b
        un = np.maximum(np.linalg.norm(u0, axis=1, keepdims=True), 1e-8)
        vn = np.maximum(np.linalg.norm(v0, axis=1, keepdims=True), 1e-8)
        u, v = u0 / un, v0 / vn
        logits = u @ v.T / .2
        row = np.exp(logits - logits.max(axis=1, keepdims=True))
        row /= row.sum(axis=1, keepdims=True)
        col = np.exp(logits - logits.max(axis=0, keepdims=True))
        col /= col.sum(axis=0, keepdims=True)
        grad = (row + col - 2 * np.eye(len(idx))) / (2 * len(idx))
        du, dv = grad @ v / .2, grad.T @ u / .2
        du = (du - u * np.sum(du * u, axis=1, keepdims=True)) / un
        dv = (dv - v * np.sum(dv * v, axis=1, keepdims=True)) / vn
        ga, gb = xs.T @ du + .0001 * a, xp.T @ dv + .0001 * b
        for w, m, variance, g in ((a, ma, va, ga), (b, mb, vb, gb)):
            m *= .9
            m += .1 * g
            variance *= .999
            variance += .001 * g * g
            w -= .005 * (m / (1 - .9 ** step)) / (np.sqrt(variance / (1 - .999 ** step)) + 1e-8)
    return a, b


def challenge_views(path, inventory):
    shared_names = inventory["candidate_shared_names"]
    private_names = [name for group in inventory["private_families"].values()
                     for name in group["names"]]
    sample = challenge_sample(path, [*shared_names, *private_names])
    source = sample.source.to_numpy()
    train, test = train_test_split(np.arange(len(sample)), test_size=.25,
                                   random_state=SEED, stratify=source)
    raw_shared = sample[shared_names].to_numpy(float)
    raw_private = sample[private_names].to_numpy(float)
    shared_scaler = StandardScaler().fit(raw_shared[train])
    private_scaler = StandardScaler().fit(raw_private[train])
    xs, xv = (np.clip(shared_scaler.transform(raw_shared[part]), -5, 5)
              for part in (train, test))
    ps, pv = (np.clip(private_scaler.transform(raw_private[part]), -5, 5)
              for part in (train, test))
    ridge = Ridge(alpha=100).fit(xs, ps)
    pred = ridge.predict(xv)
    metrics = reconstruction_metrics(pv, pred, private_names)
    glove_idx = [i for i, name in enumerate(private_names) if name.startswith("glove_")]
    metrics["glove"] = reconstruction_metrics(pv[:, glove_idx], pred[:, glove_idx],
                                               [private_names[i] for i in glove_idx])
    pca = PCA(n_components=24, random_state=SEED).fit(ps)
    ps24, pv24 = pca.transform(ps), pca.transform(pv)
    cca = CCA(n_components=6, max_iter=500).fit(xs, ps24)
    cs, cp = cca.transform(xv, pv24)
    pls = PLSRegression(n_components=6).fit(xs, ps24)
    ls, lp = pls.transform(xv, pv24)
    a, b = contrastive_projection(xs, ps24)
    u, v = xv @ a, pv24 @ b
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
    metrics["cca_heldout_canonical_correlations"] = [float(np.corrcoef(cs[:, i], cp[:, i])[0, 1])
                                                   for i in range(cs.shape[1])]
    metrics["pls_heldout_score_correlations"] = [float(np.corrcoef(ls[:, i], lp[:, i])[0, 1])
                                                for i in range(ls.shape[1])]
    metrics["contrastive_positive_cosine"] = float(np.mean(np.sum(u * v, axis=1)))
    metrics["contrastive_permuted_cosine"] = float(np.mean(np.sum(u * np.roll(v, 1, axis=0), axis=1)))
    source_transfer = {}
    for heldout_source in sorted(np.unique(source)):
        source_fit = np.flatnonzero(source != heldout_source)
        source_test = np.flatnonzero(source == heldout_source)
        sx, sv = standardized(raw_shared[source_fit], raw_shared[source_test])
        sp, st = standardized(raw_private[source_fit], raw_private[source_test])
        transferred = Ridge(alpha=100).fit(sx, sp).predict(sv)
        source_transfer[str(heldout_source)] = {
            "n": len(source_test),
            "private_pooled_r2": pooled_r2(st, transferred),
            "glove_pooled_r2": pooled_r2(st[:, glove_idx], transferred[:, glove_idx])}
    metrics["leave_one_source_out_reconstruction"] = source_transfer
    semantics = {}
    for name in ("en_positive_frame_density", "en_negative_frame_density",
                 "en_confrontation_density", "en_cooperation_density"):
        j = private_names.index(name)
        baseline = Ridge(alpha=100).fit(xs, ps[:, j]).predict(xv)
        with_glove = Ridge(alpha=100).fit(np.column_stack([xs, ps[:, glove_idx]]), ps[:, j]).predict(
            np.column_stack([xv, pv[:, glove_idx]]))
        semantics[name] = {"shared_r2": float(r2_score(pv[:, j], baseline)),
                           "shared_plus_glove_r2": float(r2_score(pv[:, j], with_glove))}
    report = {"n_sampled": len(sample), "source_counts": sample.source.value_counts().to_dict(),
              "n_unlabeled_fit": len(train), "n_unlabeled_holdout": len(test),
              "reconstruction": metrics, "glove_semantic_proxy_ablation": semantics,
              "scope": "Only x_train_final.csv was read; no challenge test rows or labels."}
    return report, (shared_scaler, ridge, raw_shared[train])


def external_private(blocks):
    full = np.column_stack([blocks[name] for name in BLOCKS])
    starts = {}
    offset = 0
    for name in BLOCKS:
        starts[name] = offset
        offset += blocks[name].shape[1]
    common = set(range(starts["nrc"], starts["nrc"] + blocks["nrc"].shape[1]))
    common.update(starts["context"] + i for i in (0, 1, 3, 4, 7, 11, 12))
    common.add(starts["length"])
    private = [i for i in range(full.shape[1]) if i not in common]
    assert len(common) == len(PORTABLE_NAMES)
    return full[:, private]


def ridge_prediction(train_x, train_y, test_x):
    fit, evaluation = standardized(train_x, test_x)
    return Ridge(alpha=10).fit(fit, train_y).predict(evaluation)


def view_augmented_prediction(shared_fit, private_fit, y_fit, shared_test, method):
    xs, xv = standardized(shared_fit, shared_test)
    ps, _ = standardized(private_fit, private_fit)
    if method == "cca":
        transform = CCA(n_components=4, max_iter=500).fit(xs, ps)
        zs, zv = transform.transform(xs), transform.transform(xv)
    elif method == "pls":
        transform = PLSRegression(n_components=4).fit(xs, ps)
        zs, zv = transform.transform(xs), transform.transform(xv)
    elif method == "contrastive":
        a, _ = contrastive_projection(xs, ps, steps=120)
        zs, zv = xs @ a, xv @ a
    else:
        raise ValueError(method)
    zs, zv = standardized(zs, zv)
    return Ridge(alpha=10).fit(np.column_stack([xs, zs]), y_fit).predict(
        np.column_stack([xv, zv]))


def external_language(frame, portable, full, full_private, language, previous,
                      challenge_reconstructor):
    local = np.flatnonzero(frame.language.to_numpy() == language)
    subset = frame.iloc[local].reset_index(drop=True)
    shared, private = portable[local], full_private[local]
    y, groups = subset.valence.to_numpy(), subset.group.to_numpy()
    outer = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=1234)
    train, test = next(outer.split(subset, groups=groups))
    assert previous["holdout_indices"] == local[test].tolist()
    direct = ridge_prediction(shared[train], y[train], shared[test])
    selected_teacher = previous["selected_teacher_on_dev"]
    numeric = {"hybrid_portable": portable[local], "hybrid_full": full[local]}
    # Recompute the frozen teacher's predictions strictly out of fold on outer train.
    teacher = teacher_oof(subset, train, groups, numeric,
                          "both" if language == "en" else "word", selected_teacher)
    distilled = fit_student(shared[train], y[train], teacher, shared[test], .5, "mse")
    predictions = {"direct_student": direct, "distilled_student_050": distilled,
                   "oracle_both_views": ridge_prediction(
                       np.column_stack([shared[train], private[train]]), y[train],
                       np.column_stack([shared[test], private[test]]))}
    for method in ("cca", "pls", "contrastive"):
        predictions[method] = view_augmented_prediction(
            shared[train], private[train], y[train], shared[test], method)
    fit, evaluation = standardized(shared[train, :22], shared[test, :22])
    ps, _ = standardized(private[train], private[train])
    imputer = Ridge(alpha=100).fit(fit, ps)
    predicted_fit, predicted_test = imputer.predict(fit), imputer.predict(evaluation)
    predictions["conditional_imputation"] = ridge_prediction(
        np.column_stack([shared[train], predicted_fit]), y[train],
        np.column_stack([shared[test], predicted_test]))
    challenge_scaler, challenge_imputer, challenge_shared = challenge_reconstructor
    source_input = np.clip(challenge_scaler.transform(shared[:, :22]), -5, 5)
    competition_private_estimate = challenge_imputer.predict(source_input)
    predictions["competition_view_imputation"] = ridge_prediction(
        np.column_stack([shared[train], competition_private_estimate[train]]), y[train],
        np.column_stack([shared[test], competition_private_estimate[test]]))
    lower = np.quantile(challenge_shared, .01, axis=0)
    upper = np.quantile(challenge_shared, .99, axis=0)
    outside = (shared[:, :22] < lower) | (shared[:, :22] > upper)
    result = {name: score(y[test], pred) for name, pred in predictions.items()}
    for name in ("oracle_both_views", "cca", "pls", "contrastive", "conditional_imputation",
                 "competition_view_imputation", "distilled_student_050"):
        result[name]["pearson_gain_vs_direct_ci95"] = grouped_ci(
            y[test], predictions[name], direct, groups[test], repeats=1000)
        result[name]["ccc_gain_vs_direct_ci95"] = grouped_ccc_ci(
            y[test], predictions[name], direct, groups[test])
        result[name]["residual_correlation_vs_direct"] = float(np.corrcoef(
            y[test] - predictions[name], y[test] - direct)[0, 1])
    return {"n_fit": len(train), "n_holdout": len(test),
            "n_holdout_dates": len(np.unique(groups[test])), "metrics": result,
            "external_shared_coordinates_outside_challenge_1_99_percentiles": float(np.mean(outside)),
            "warning": "Same held-out dates as the prior distillation report; their scores were already viewed there. No method was selected on these labels."}


def run(lexicon_zip, prior_metrics):
    path = ROOT / "data/x_train_final.csv"
    inventory = feature_inventory(path)
    challenge, reconstructor = challenge_views(path, inventory)
    frame = load_rated_clips()
    lexicon = load_lexicon(lexicon_zip)
    blocks = extract_blocks(frame[["english", "text"]], lexicon, BLOCKS)
    portable = portable_features(blocks)
    full = np.column_stack([blocks[name] for name in BLOCKS])
    private = external_private(blocks)
    prior = json.loads(prior_metrics.read_text())["results"]
    return {"scope": "Valence only; Arousal and v7/v8 untouched; no submission generated",
            "inventory": inventory, "challenge_unlabeled": challenge,
            "canadian_simulation": {lang: external_language(frame, portable, full, private,
                                                            lang, prior[lang], reconstructor)
                                    for lang in ("fr", "en")},
            "interpretation_warning": "Reconstructed features are deterministic functions of shared features; they cannot add information. Canadian private features are not coordinate-compatible with challenge private features."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--prior-metrics", type=Path,
                        default=ROOT / "felix_work/outputs/valence_distillation_study/metrics.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/valence_multiview_study/metrics.json")
    args = parser.parse_args()
    report = run(args.lexicon_zip, args.prior_metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
