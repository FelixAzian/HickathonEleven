"""Teste des colonnes reproductibles du concours sur le split officiel d'EmoBank.

python -m experiments.arousal_emobank chemin/vers/emobank.csv
"""

import argparse
import csv
from io import TextIOWrapper
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from scripts.arousal_projection import concordance
from scripts.nrc_arousal import _LEXICON_ARCHIVE, _LEXICON_MEMBER, _TOKEN, _matched_terms


def charger_vad():
    arousal, valence = {}, {}
    with ZipFile(_LEXICON_ARCHIVE) as archive, archive.open(_LEXICON_MEMBER) as f:
        for row in csv.DictReader(TextIOWrapper(f, encoding="utf-8-sig"), delimiter="\t"):
            term = " ".join(row["term"].casefold().split())
            arousal[term] = (float(row["arousal"]) + 1) / 2
            valence[term] = (float(row["valence"]) + 1) / 2
    return arousal, valence


def features(text, arousal, valence):
    tokens = _TOKEN.findall(text.casefold())
    a, v = [], []
    for start, size, score in _matched_terms(tokens, arousal):
        term = " ".join(tokens[start:start + size])
        a.extend([score] * size)
        v.extend([valence[term]] * size)
    a, v = np.asarray(a), np.asarray(v)
    high = a > 0.6
    return {
        "nrc_A_mean": a.mean() if a.size else 0.5,
        "nrc_A_std": a.std() if a.size else 0.0,
        "nrc_A_q90": np.quantile(a, 0.9) if a.size else 0.5,
        "nrc_A_fraction_above_060": high.mean() if a.size else 0.0,
        "nrc_V_mean": v.mean() if v.size else 0.5,
        "nrc_V_std": v.std() if v.size else 0.0,
        "ctx_negative_high_arousal_fraction": ((v < 0.4) & high).mean() if a.size else 0.0,
        "ctx_positive_high_arousal_fraction": ((v > 0.6) & high).mean() if a.size else 0.0,
        "nrc_hit_count_log": np.log1p(a.size),
        "native_end_exclamation": float(text.rstrip().endswith("!")),
        "native_end_question": float(text.rstrip().endswith("?")),
    }


def fit_emobank(path, lexicons, target="A"):
    data = pd.read_csv(path, keep_default_na=False)
    if target not in {"A", "V"}:
        raise ValueError("EmoBank target must be A or V")
    if not data[target].between(1, 5).all() or data["text"].str.strip().eq("").any():
        raise ValueError("Notes ou textes EmoBank invalides.")
    x = pd.DataFrame([features(t, *lexicons) for t in data.text])
    y = (data[target] - 1) / 4
    train = data.split == "train"
    dev = data.split == "dev"
    test = data.split == "test"
    model = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=8,
                                          min_samples_leaf=35, l2_regularization=1,
                                          early_stopping=False, random_state=42)
    model.fit(x[train], y[train])
    model_dev = model.predict(x[dev])
    calibration = y[dev].mean(), model_dev.mean(), y[dev].std(ddof=0) / model_dev.std()
    print(f"EmoBank {target}: {train.sum()} phrases d'apprentissage, {dev.sum()} de calibration, "
          f"{test.sum()} de test, {x.shape[1]} variables")
    for nom, pred_dev, pred_test in [
        ("NRC", x.loc[dev, "nrc_A_mean"].to_numpy(), x.loc[test, "nrc_A_mean"].to_numpy()),
        ("Boosting", model_dev, model.predict(x[test])),
    ]:
        # Même calibration pour les deux méthodes, estimée sur le split dev.
        scale = y[dev].std(ddof=0) / pred_dev.std()
        adjusted = np.clip(y[dev].mean() + scale * (pred_test - pred_dev.mean()), 0, 1)
        target = y[test].to_numpy()
        print(f"{nom}: CCC brut {concordance(target, pred_test):.3f}, "
              f"CCC calibré {concordance(target, adjusted):.3f}, "
              f"Pearson brut {np.corrcoef(target, pred_test)[0, 1]:.3f}")
    return model, calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("emobank")
    args = parser.parse_args()
    fit_emobank(args.emobank, charger_vad())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
