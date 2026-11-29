"""Test a human-label NRC feature transfer before touching challenge submissions.

Requires the separately downloaded official NRC VAD v2.1 zip. The lexicon is
not redistributed. No challenge labels or pretrained model weights are used.
"""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from felix_work.scripts.evaluate_nrc_reference import LEXICON_MEMBER, TOKENS
from felix_work.scripts.make_domain_submission import fit_models, matrix
from felix_work.scripts.train_transfer import ROOT, TARGETS, ccc, group_split, metrics


FEATURES = (
    "nrc_word_coverage", "nrc_V_mean", "nrc_V_std", "nrc_V_q10", "nrc_V_q90",
    "nrc_V_fraction_below_040", "nrc_V_fraction_above_060",
    "nrc_A_mean", "nrc_A_std", "nrc_A_q10", "nrc_A_q90",
    "nrc_A_fraction_above_060", "nrc_D_mean", "nrc_D_std",
)
CORE_FEATURES = (
    "nrc_word_coverage", "nrc_V_mean", "nrc_V_std",
    "nrc_A_mean", "nrc_A_std", "nrc_A_fraction_above_060",
    "nrc_D_mean", "nrc_D_std",
)


def load_lexicon(path):
    with zipfile.ZipFile(path) as archive:
        frame = pd.read_csv(io.BytesIO(archive.read(LEXICON_MEMBER)), sep="\t")
    return {str(row.term): (np.array([row.valence, row.arousal, row.dominance],
                                     dtype=float) + 1) / 2
            for row in frame.itertuples(index=False)}


def extract_features(text, lexicon):
    words = TOKENS.findall(str(text).lower())
    hits = np.asarray([lexicon[word] for word in words if word in lexicon])
    if not len(hits):
        return [0, 0.5, 0, 0.5, 0.5, 0, 0,
                0.5, 0, 0.5, 0.5, 0, 0.5, 0]
    v, a, d = hits.T
    return [len(hits) / max(len(words), 1), v.mean(), v.std(),
            np.quantile(v, 0.1), np.quantile(v, 0.9),
            np.mean(v < 0.4), np.mean(v > 0.6),
            a.mean(), a.std(), np.quantile(a, 0.1), np.quantile(a, 0.9),
            np.mean(a > 0.6), d.mean(), d.std()]


def load_rated_clips():
    clips = pd.read_csv(ROOT / "external/emotionTranscripts/hansardExtractedVideoTranscripts.csv")
    ratings = pd.read_csv(ROOT / "external/emotionTranscripts/fullCodingData.csv")
    frame = clips.merge(ratings, left_on="ID_main", right_on="Video", validate="one_to_one")
    frame["valence"] = frame[[f"t{i}SentAvg" for i in (1, 2, 3)]].mean(axis=1) / 10
    frame["arousal"] = frame[[f"t{i}ActAvg" for i in (1, 2, 3)]].mean(axis=1) / 10
    frame["language"] = np.where(frame.French.eq(1), "fr", "en")
    frame["text"] = np.where(frame.language.eq("fr"), frame.floor, frame.english)
    return frame.rename(columns={"Date": "group"}).dropna(
        subset=["english", "text", "group", *TARGETS]
    ).reset_index(drop=True)


def make_model(kind, alpha=1):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=7,
                                         min_samples_leaf=20, l2_regularization=5,
                                         learning_rate=0.035, random_state=2026)


def fit_portable(x, y, train, dev):
    candidates = {}
    for feature_set, names in (("core", CORE_FEATURES), ("full", FEATURES)):
        columns = [FEATURES.index(name) for name in names]
        for kind, alpha in (("ridge", 1), ("ridge", 10), ("ridge", 100), ("hgb", 0)):
            name = f"{feature_set}_{kind}_{alpha}"
            model = make_model(kind, alpha).fit(x[np.ix_(train, columns)], y[train])
            candidates[name] = (model, columns,
                                metrics(y[dev], model.predict(x[np.ix_(dev, columns)])))
    best = max(candidates, key=lambda name: candidates[name][2]["ccc"])
    return best, candidates[best][0], candidates[best][1], {
        name: values[2] for name, values in candidates.items()
    }


def bootstrap_delta(truth, baseline, candidate, groups, repetitions=1000):
    rng = np.random.default_rng(2026)
    unique = np.unique(groups)
    positions = [np.flatnonzero(groups == group) for group in unique]
    deltas = []
    for _ in range(repetitions):
        take = np.concatenate([positions[i] for i in rng.integers(0, len(unique), len(unique))])
        deltas.append(ccc(truth[take], candidate[take]) - ccc(truth[take], baseline[take]))
    return {"delta": float(ccc(truth, candidate) - ccc(truth, baseline)),
            "ci_95": np.quantile(deltas, [0.025, 0.975]).tolist(),
            "n_groups": len(unique)}


def grouped_cv(frame, x):
    outer = GroupKFold(n_splits=5)
    result = {}
    for language in ("en", "fr"):
        result[language] = {}
        for target in TARGETS:
            result[language][target] = {"indices": [], "text": [], "blend": [],
                                        "share_by_fold": [], "model_by_fold": []}
    for fold, (outer_train, outer_test) in enumerate(
        outer.split(frame, groups=frame.group)
    ):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=3026 + fold)
        local_train, local_dev = next(splitter.split(
            frame.iloc[outer_train], groups=frame.iloc[outer_train].group
        ))
        train, dev = outer_train[local_train], outer_train[local_dev]
        for target in TARGETS:
            y = frame[target].to_numpy()
            selected, model, columns, _ = fit_portable(x, y, train, dev)
            for language in ("en", "fr"):
                train_lang = train[frame.iloc[train].language.to_numpy() == language]
                dev_lang = dev[frame.iloc[dev].language.to_numpy() == language]
                test_lang = outer_test[frame.iloc[outer_test].language.to_numpy() == language]
                vectorizers, text_models = fit_models(frame.iloc[train_lang], language)
                kind, text_model = text_models[target]
                def text_pred(indices):
                    return text_model.predict(matrix(vectorizers, frame.iloc[indices].text, kind))
                td, tt = text_pred(dev_lang), text_pred(test_lang)
                pdv = model.predict(x[np.ix_(dev_lang, columns)])
                pt = model.predict(x[np.ix_(test_lang, columns)])
                shares = (0, 0.1, 0.25, 0.5, 1)
                share = max(shares, key=lambda s: ccc(y[dev_lang], (1 - s) * td + s * pdv))
                record = result[language][target]
                record["indices"].extend(test_lang.tolist())
                record["text"].extend(tt.tolist())
                record["blend"].extend(((1 - share) * tt + share * pt).tolist())
                record["share_by_fold"].append(share)
                record["model_by_fold"].append(selected)
    summary = {}
    for language, by_target in result.items():
        summary[language] = {}
        for target, values in by_target.items():
            indices = np.asarray(values["indices"], dtype=int)
            truth = frame.iloc[indices][target].to_numpy()
            base = np.asarray(values["text"])
            blend = np.asarray(values["blend"])
            summary[language][target] = {
                "n": len(indices),
                "share_by_fold": values["share_by_fold"],
                "model_by_fold": values["model_by_fold"],
                "text": metrics(truth, base),
                "blend": metrics(truth, blend),
                "gain": bootstrap_delta(truth, base, blend,
                                         frame.iloc[indices].group.to_numpy()),
            }
    return summary


def evaluate(zip_path):
    lexicon = load_lexicon(zip_path)
    frame = load_rated_clips()
    x = np.asarray([extract_features(text, lexicon) for text in frame.english])
    train, dev, test = group_split(frame)
    report = {"source": "Canadian parliamentary human text ratings",
              "n": {"train": len(train), "dev": len(dev), "test": len(test)},
              "groups": {"train": int(frame.iloc[train].group.nunique()),
                         "dev": int(frame.iloc[dev].group.nunique()),
                         "test": int(frame.iloc[test].group.nunique())},
              "features": FEATURES, "targets": {}}
    fitted = {}
    for col, target in enumerate(TARGETS):
        y = frame[target].to_numpy()
        best, model, columns, scores = fit_portable(x, y, train, dev)
        fitted[target] = (model, columns)
        test_pred = model.predict(x[np.ix_(test, columns)])
        lexical = x[test, FEATURES.index("nrc_V_mean" if target == "valence" else "nrc_A_mean")]
        report["targets"][target] = {
            "selected": best,
            "dev": scores,
            "test": metrics(y[test], test_pred),
            "lexical_test": metrics(y[test], lexical),
            "test_by_language": {
                language: metrics(y[indices], model.predict(x[np.ix_(indices, columns)]))
                for language in ("en", "fr")
                for indices in [test[frame.iloc[test].language.to_numpy() == language]]
            },
        }
    # Check whether the portable signal adds anything to the existing
    # domain text model on the same held-out dates, separately by language.
    report["blend_comparison"] = {}
    for language in ("en", "fr"):
        local_train = frame.iloc[train].query("language == @language")
        vectorizers, text_models = fit_models(local_train, language)
        for target in TARGETS:
            kind, text_model = text_models[target]
            dev_lang = dev[frame.iloc[dev].language.to_numpy() == language]
            test_lang = test[frame.iloc[test].language.to_numpy() == language]
            def predict_text(indices):
                return text_model.predict(matrix(vectorizers, frame.iloc[indices].text, kind))
            td, tt = predict_text(dev_lang), predict_text(test_lang)
            portable, columns = fitted[target]
            pdv = portable.predict(x[np.ix_(dev_lang, columns)])
            pt = portable.predict(x[np.ix_(test_lang, columns)])
            y_dev, y_test = frame.iloc[dev_lang][target].to_numpy(), frame.iloc[test_lang][target].to_numpy()
            # On source labels, fit a single mixing coefficient using dev only.
            shares = (0, 0.1, 0.25, 0.5, 1)
            scored = {share: ccc(y_dev, (1 - share) * td + share * pdv) for share in shares}
            selected_share = max(shares, key=lambda share: scored[share])
            report["blend_comparison"].setdefault(language, {})[target] = {
                "n_dev": len(dev_lang), "n_test": len(test_lang),
                "selected_portable_share": selected_share,
                "dev_ccc_by_share": scored,
                "text_test": metrics(y_test, tt),
                "blended_test": metrics(y_test, (1 - selected_share) * tt + selected_share * pt),
            }
    report["grouped_cv"] = grouped_cv(frame, x)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/portable_vad_probe/metrics.json")
    args = parser.parse_args()
    result = evaluate(args.lexicon_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for target, values in result["targets"].items():
        print(target, values["selected"], round(values["test"]["ccc"], 3), flush=True)
    for language, targets in result["blend_comparison"].items():
        for target, values in targets.items():
            print(language, target, "share", values["selected_portable_share"],
                  "text", round(values["text_test"]["ccc"], 3),
                  "blend", round(values["blended_test"]["ccc"], 3), flush=True)
    print(args.output)


if __name__ == "__main__":
    main()
