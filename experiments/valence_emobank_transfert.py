"""Prépare la valence EmoBank en phrases anglaises et en discours français."""

import argparse
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.arousal_emobank import charger_vad, features, fit_emobank
from experiments.arousal_emobank_transfert import AROUSAL, DATA, EN, FR, VALENCE, predict
from scripts.nrc_arousal import _WORD, _split_chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("emobank", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    lexicons = charger_vad()
    model, calibration = fit_emobank(args.emobank, lexicons, target="V")
    cols = list(model.feature_names_in_)

    @lru_cache(maxsize=8192)
    def phrase_features(phrase):
        row = features(phrase, *lexicons)
        return tuple(row[c] for c in cols)

    base = pd.read_csv(args.data / "submission_emobank_en_phrases_fr_discours.csv",
                       dtype={"id": str}, float_precision="round_trip")
    template = pd.read_csv(args.data / "y_test_zero.csv", dtype={"id": str})
    if not (base.columns.equals(template.columns) and base.id.equals(template.id)
            and base.id.is_unique):
        raise ValueError("Le fichier de référence ne correspond pas au template")
    values = np.empty(len(base))
    seen = 0
    for batch in pd.read_csv(args.data / "x_test_final.csv", chunksize=2000,
                             usecols=["id", "source", "clean_text", *cols],
                             dtype={"id": str, "clean_text": str}, keep_default_na=False):
        end = seen + len(batch)
        if not batch.id.equals(base.id.iloc[seen:end]) or not batch.source.isin(EN | FR).all():
            raise ValueError("Désalignement des features et du template")
        english = batch.source.isin(EN).to_numpy()
        french = batch.source.isin(FR).to_numpy()
        values[seen:end] = base.iloc[seen:end][VALENCE]
        if french.any():
            values[seen:end][french] = predict(model, calibration, batch.loc[french, cols])
        owners, weights, rows = [], [], []
        for pos in np.flatnonzero(english):
            chunks = [(part.strip(), len(_WORD.findall(part)))
                      for part in _split_chunks(batch.clean_text.iat[pos], protect_abbreviations=True)
                      if _WORD.search(part)]
            if len(chunks) <= 1:
                values[seen + pos] = predict(model, calibration, batch.loc[[batch.index[pos]], cols])[0]
                continue
            for part, weight in chunks:
                owners.append(pos)
                weights.append(weight)
                rows.append(phrase_features(part))
        if rows:
            chunk_x = pd.DataFrame.from_records(rows, columns=cols)
            chunk_scores = predict(model, calibration, chunk_x)
            totals = np.bincount(owners, weights=weights, minlength=len(batch))
            sums = np.bincount(owners, weights=np.asarray(weights) * chunk_scores,
                               minlength=len(batch))
            multi = totals > 0
            values[seen:end][multi] = sums[multi] / totals[multi]
        seen = end
        if seen % 50000 == 0:
            print(f"{seen} discours", flush=True)
    if seen != len(base) or not np.isfinite(values).all() or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Scores invalides ou test incomplet")
    output = base.copy()
    output[VALENCE] = values
    destination = args.data / "submission_emobank_valence_en_phrases_fr_discours.csv"
    with TemporaryDirectory(dir=args.data) as temp:
        staging = Path(temp) / destination.name
        output.to_csv(staging, index=False)
        staging.replace(destination)
    print(f"{len(output)} discours; colonne arousal reprise sans modification.")
    print(destination)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
