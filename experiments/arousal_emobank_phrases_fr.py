"""Agrège les phrases françaises avec le même modèle EmoBank que les anglaises."""

import argparse
from functools import lru_cache
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.arousal_emobank import charger_vad, features, fit_emobank
from experiments.arousal_emobank_transfert import AROUSAL, VALENCE, DATA, EN, FR, predict
from scripts.arousal_rules import french_lexicon
from scripts.nrc_arousal import _WORD


BOUNDARY = re.compile(
    r"(?i:\b(?:m|mm|mme|mmes|mlle|mlles|dr|pr|art|al)\.)(?=[ \t]+\S)"
    r"|(?<=\d)\.(?=\d)|(?P<end>[.!?\n]+[»”\"]*)"
)


def phrases(text):
    start = 0
    out = []
    for match in BOUNDARY.finditer(text):
        if match.lastgroup == "end":
            out.append(text[start:match.end()].strip())
            start = match.end()
    out.append(text[start:].strip())
    return [(part, count) for part in out if (count := len(_WORD.findall(part)))]


def exemples_monophrases(data, model, calibration):
    cols = list(model.feature_names_in_)
    records = []
    for batch in pd.read_csv(data / "x_train_final.csv", chunksize=24000, keep_default_na=False,
                             usecols=["source", "clean_text", "log_n_sentences", *cols]):
        rows = batch.loc[batch.source.isin(FR) & np.isclose(batch.log_n_sentences, np.log(2))]
        rows = rows.loc[rows.clean_text.map(lambda text: len(phrases(text)) == 1)]
        if len(rows):
            records.append(pd.DataFrame({"phrase": rows.clean_text.str.strip(),
                                         "score": predict(model, calibration, rows[cols])}))
    return pd.concat(records).groupby("phrase").score.mean().to_dict()


def pool_batch(texts, direct, known, make_features, model, calibration):
    out = direct.copy()
    owners, weights, values = [], [], []
    missing = {}
    n_exact = 0
    for pos, text in enumerate(texts):
        parts = phrases(text)
        if len(parts) <= 1:
            continue
        for part, weight in parts:
            owners.append(pos)
            weights.append(weight)
            score = known.get(part)
            if score is None:
                missing.setdefault(part, []).append(len(values))
            else:
                n_exact += 1
            values.append(score)
    if owners:
        if missing:
            x = pd.DataFrame.from_records([make_features(part) for part in missing],
                                          columns=model.feature_names_in_)
            for positions, score in zip(missing.values(), predict(model, calibration, x)):
                for i in positions:
                    values[i] = score
        totals = np.bincount(owners, weights=weights, minlength=len(out))
        sums = np.bincount(owners, weights=np.multiply(weights, values), minlength=len(out))
        multi = totals > 0
        out[multi] = sums[multi] / totals[multi]
    return out, len(set(owners)), len(values), n_exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("emobank", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    data = args.data
    en = charger_vad()
    model, calibration = fit_emobank(args.emobank, en)
    cols = list(model.feature_names_in_)
    fr = tuple(french_lexicon(data / "NRC-VAD-Lexicon.zip", axis) for axis in en)
    known = exemples_monophrases(data, model, calibration)
    print(f"{len(known)} phrases françaises distinctes référencées dans le train", flush=True)

    @lru_cache(maxsize=8192)
    def make_features(text):
        row = features(text, *fr)
        return tuple(row[c] for c in cols)

    options = {"dtype": {"id": str}, "float_precision": "round_trip", "keep_default_na": False}
    base = pd.read_csv(data / "submission_emobank_en_phrases_fr_discours.csv", **options)
    template = pd.read_csv(data / "y_test_zero.csv", **options)
    if not (base.columns.equals(template.columns) and base.id.is_unique
            and base.id.equals(template.id)):
        raise ValueError("Identifiants ou colonnes incompatibles avec le template")
    scores = base[AROUSAL].to_numpy(copy=True)
    seen = n_fr = n_multi = n_phrases = n_exact = 0
    for batch in pd.read_csv(data / "x_test_final.csv", chunksize=3000,
                             usecols=["id", "source", "clean_text", *cols], **options):
        expected = base.iloc[seen:seen + len(batch)]
        if not (batch.id.equals(expected.id) and batch.source.isin(EN | FR).all()
                and np.array_equal(batch.nrc_V_mean, expected[VALENCE])):
            raise ValueError("Désalignement du test et du fichier de référence")
        seen += len(batch)
        rows = batch.loc[batch.source.isin(FR)]
        if rows.empty:
            continue
        direct = scores[rows.index]
        if not np.allclose(direct, predict(model, calibration, rows[cols]), rtol=0, atol=1e-12):
            raise ValueError("Le modèle ou la calibration diffère du fichier de référence")
        pooled, multi, n, exact = pool_batch(rows.clean_text, direct, known, make_features,
                                             model, calibration)
        scores[rows.index] = pooled
        n_fr += len(rows)
        n_multi += multi
        n_phrases += n
        n_exact += exact
    if seen != len(base) or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Scores invalides ou test incomplet")
    base[AROUSAL] = scores
    output = data / "submission_emobank_phrases_fr_en.csv"
    with TemporaryDirectory(dir=data) as temp:
        staging = Path(temp) / output.name
        base.to_csv(staging, index=False)
        staging.replace(output)
    print(f"{n_fr} discours français, {n_multi} multiphrases. Sur leurs {n_phrases} phrases, "
          f"{n_exact} reprises du train et {n_phrases - n_exact} calculées avec le lexique français.")
    print(output)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
