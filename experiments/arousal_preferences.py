"""Compare les préférences de Luna au NRC et à une régression par paires."""

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.arousal_rules import EN_MODIFIERS, FR_MODIFIERS, french_lexicon
from scripts.nrc_arousal import load_arousal_lexicon, score_arousal_chunks


DATA = Path(__file__).resolve().parents[1] / "data"
FEATURES = ["moyenne_NRC", "fraction_NRC_forte", "exclamation", "question", "intensificateurs"]


def features(text, lexicon, modifiers):
    chunks = score_arousal_chunks(text, lexicon)
    hits = sum(c["nrc_hit_count"] for c in chunks)
    words = re.findall(r"[^\W\d_]+", text.casefold())
    return np.array([
        sum(c["nrc_hit_count"] * c["arousal_mean"] for c in chunks) / hits if hits else 0.5,
        sum(c["nrc_hit_count"] * c["high_arousal_fraction"] for c in chunks) / hits if hits else 0,
        float("!" in text),
        float("?" in text),
        sum(modifiers.get(word, 1) > 1 for word in words) / max(len(words), 1),
    ])


def fit(differences, labels):
    # Les deux orientations reçoivent ensemble le poids d'une seule paire.
    model = make_pipeline(StandardScaler(with_mean=False),
                          LogisticRegression(fit_intercept=False, C=1.0))
    x = np.vstack([differences, -differences])
    y = np.concatenate([labels, 1 - labels])
    model.fit(x, y, logisticregression__sample_weight=np.full(len(y), 0.5))
    return model


def nrc_logit(values):
    return logit(np.clip(values[:, 0], 0.001, 0.999))


def fit_correction(a, b, y):
    # Le NRC fixe le niveau de départ. Les autres features apprennent le résidu.
    delta = a[:, 1:] - b[:, 1:]
    scale = np.sqrt(np.mean(delta ** 2, axis=0))
    scale[scale == 0] = 1
    delta = delta / scale
    offset = nrc_logit(a) - nrc_logit(b)

    def loss(weights):
        margin = offset + delta @ weights
        value = (np.logaddexp(0, margin) - y * margin).sum() + weights @ weights / 2
        grad = delta.T @ (expit(margin) - y) + weights
        return value, grad

    result = minimize(loss, np.zeros(delta.shape[1]), jac=True, method="BFGS")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x / scale


def main():
    pairs = pd.read_csv(DATA / "arousal_30_paires.csv")
    votes = pd.read_csv(DATA / "arousal_reponses_luna.csv").set_index("paire")
    pairs.index = np.arange(1, 1 + len(pairs))
    assert votes.index.is_unique and set(pairs.index) == set(votes.index)
    pairs["luna"] = votes["decision"]
    ids = set(pairs["id_a"]) | set(pairs["id_b"])
    sources = {}
    for batch in pd.read_csv(DATA / "x_train_final.csv", usecols=["id", "source"], chunksize=100000):
        sources.update(batch[batch["id"].isin(ids)].set_index("id")["source"].to_dict())
        if len(sources) == len(ids):
            break
    en = load_arousal_lexicon()
    fr = french_lexicon(DATA / "NRC-VAD-Lexicon.zip", en)
    left, right = [], []
    for row in pairs.itertuples():
        assert sources[row.id_a] == sources[row.id_b]
        args = (fr, FR_MODIFIERS) if sources[row.id_a] in ("assemblee", "senat") else (en, EN_MODIFIERS)
        left.append(features(row.A, *args))
        right.append(features(row.B, *args))
    left, right = np.array(left), np.array(right)
    x = left - right
    ranked = pairs["luna"].isin(["A", "B"]).to_numpy()
    dx = x[ranked]
    y = (pairs.loc[ranked, "luna"] == "A").to_numpy(dtype=int)
    margins = np.empty(len(y))
    corrected = np.empty(len(y))
    a, b = left[ranked], right[ranked]
    for train, test in LeaveOneOut().split(dx):
        margins[test] = fit(dx[train], y[train]).decision_function(dx[test])
        beta = fit_correction(a[train], b[train], y[train])
        corrected[test] = nrc_logit(a[test]) - nrc_logit(b[test]) + dx[test, 1:] @ beta
    for name, scores in [("NRC", dx[:, 0]), ("logistique", margins), ("NRC corrige", corrected)]:
        correct = np.sum(scores * (2 * y - 1) > 0)
        print(f"{name}: {correct}/{len(y)} sens corrects, {np.sum(scores == 0)} ex aequo")
    final = fit(dx, y)
    pairs["marge_modele"] = final.decision_function(x)
    pairs.loc[ranked, "marge_modele"] = margins
    pairs["marge_NRC"] = x[:, 0]
    pairs[["luna", "marge_modele", "marge_NRC"]].to_csv(
        DATA / "arousal_preferences_diagnostic.csv", index_label="paire", quoting=csv.QUOTE_MINIMAL)
    print(dict(zip(FEATURES, final[-1].coef_[0].round(2))))

    prototype = pd.read_csv(DATA / "arousal_prototype_phrases.csv")
    if not prototype.source.isin(["uk_commons", "us_congress"]).all():
        raise ValueError("Le prototype attend des discours anglophones.")
    feats = np.vstack([features(t, en, EN_MODIFIERS) for t in prototype.chunk_text])
    center = np.vstack([a, b]).mean(axis=0)
    beta = fit_correction(a, b, y)
    prototype["sigmoide"] = expit(final.decision_function(feats - center))
    prototype["NRC_corrige"] = expit(nrc_logit(feats) + (feats[:, 1:] - center[1:]) @ beta)
    results = []
    for speech_id, group in prototype.groupby("id"):
        row = {"id": speech_id, "nrc_A_mean": group.nrc_A_mean.iloc[0]}
        for column in ["sigmoide", "NRC_corrige"]:
            row[column] = np.average(group[column], weights=group.word_count)
        results.append(row)
    speeches = pd.DataFrame(results)
    assert speeches[["sigmoide", "NRC_corrige"]].apply(lambda s: s.between(0, 1).all()).all()
    speeches.to_csv(DATA / "arousal_prototype_indices.csv", index=False)
    print(len(prototype), "phrases,", len(speeches), "discours")
    print(speeches.drop(columns="id").agg(["min", "mean", "max"]).round(3))


if __name__ == "__main__":
    main()
