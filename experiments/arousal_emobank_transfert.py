"""Compare le même modèle EmoBank sur discours entiers et sur phrases anglaises.

python -m experiments.arousal_emobank_transfert chemin/vers/emobank.csv
"""

import argparse
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.arousal_emobank import charger_vad, features, fit_emobank
from scripts.nrc_arousal import _WORD, _split_chunks


DATA = Path(__file__).resolve().parents[1] / "data"
AROUSAL = "arousal_chunks_weighted_mean"
VALENCE = "valence_chunks_weighted_mean"
EN = {"uk_commons", "us_congress"}
FR = {"assemblee", "senat"}


def predict(model, calibration, frame):
    target_mean, pred_mean, scale = calibration
    return np.clip(target_mean + scale * (model.predict(frame) - pred_mean), 0, 1)


def compare_batch(batch, model, calibration, phrase_features):
    cols = list(model.feature_names_in_)
    if not batch.source.isin(EN | FR).all():
        raise ValueError("Source inconnue")
    english = batch.source.isin(EN).to_numpy()
    whole = batch.nrc_A_mean.to_numpy(dtype=float, copy=True)
    if english.any():
        whole[english] = predict(model, calibration, batch.loc[english, cols])
    pooled = whole.copy()
    counts = np.zeros(len(batch), dtype=int)
    owners, weights, rows = [], [], []
    for i in np.flatnonzero(english):
        chunks = []
        for phrase in _split_chunks(batch.clean_text.iat[i], protect_abbreviations=True):
            weight = len(_WORD.findall(phrase))
            if weight:
                chunks.append((phrase.strip(), weight))
        counts[i] = len(chunks)
        # Un seul passage (ou texte sans mots) conserve le score du discours.
        if len(chunks) > 1:
            for phrase, weight in chunks:
                owners.append(i)
                weights.append(weight)
                rows.append(phrase_features(phrase))
    if rows:
        chunks = pd.DataFrame.from_records(rows, columns=cols)
        scores = predict(model, calibration, chunks)
        totals = np.bincount(owners, weights=weights, minlength=len(batch))
        weighted = np.bincount(owners, weights=weights * scores, minlength=len(batch))
        multi = totals > 0
        pooled[multi] = weighted[multi] / totals[multi]
    return pd.DataFrame({
        "id": batch.id.to_numpy(), VALENCE: batch.nrc_V_mean.to_numpy(),
        "source": batch.source.to_numpy(), "phrases": counts,
        "discours": whole, "phrases_ponderees": pooled,
    })


def etendre_francais(data, model, calibration):
    # Les scores anglais par phrase existent déjà. Pour le français, les
    # neuf variables lexicales issues de la traduction sont au niveau discours.
    options = {"dtype": {"id": str}, "float_precision": "round_trip"}
    base = pd.read_csv(data / "submission_emobank_phrases_ponderees.csv", **options)
    template = pd.read_csv(data / "y_test_zero.csv", **options)
    if not (base.columns.equals(template.columns) and base.id.equals(template.id)
            and base.id.is_unique and base.id.notna().all()):
        raise ValueError("La soumission par phrases ne correspond pas au template")
    cols = list(model.feature_names_in_)
    scores = base[AROUSAL].to_numpy(copy=True)
    start = 0
    n_fr = 0
    for batch in pd.read_csv(data / "x_test_final.csv", usecols=["id", "source", *cols],
                             chunksize=20000, **options):
        end = start + len(batch)
        expected = base.iloc[start:end]
        if not (batch.id.equals(expected.id) and batch.source.isin(EN | FR).all()
                and np.array_equal(batch.nrc_V_mean, expected[VALENCE])):
            raise ValueError("Identifiants, sources ou valence incompatibles")
        french = batch.source.isin(FR)
        if french.any():
            if not np.array_equal(batch.loc[french, "nrc_A_mean"], expected.loc[french, AROUSAL]):
                raise ValueError("Le témoin français du fichier de départ doit être le NRC brut")
            scores[batch.index[french]] = predict(model, calibration, batch.loc[french, cols])
            n_fr += int(french.sum())
        start = end
    if start != len(base) or not n_fr or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Soumission incomplète ou score invalide")
    base[AROUSAL] = scores
    name = "submission_emobank_en_phrases_fr_discours.csv"
    with TemporaryDirectory(dir=data) as temp:
        staging = Path(temp) / name
        base.to_csv(staging, index=False)
        staging.replace(data / name)
    print(f"{n_fr} discours français traités, {len(base)} lignes dans {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("emobank", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--etendre-francais", action="store_true",
                        help="Applique le modèle aux colonnes fournies des discours français.")
    args = parser.parse_args()
    lexicons = charger_vad()
    model, calibration = fit_emobank(args.emobank, lexicons)
    if args.etendre_francais:
        etendre_francais(args.data, model, calibration)
        return
    cols = list(model.feature_names_in_)

    @lru_cache(maxsize=8192)
    def phrase_features(phrase):
        row = features(phrase, *lexicons)
        return tuple(row[c] for c in cols)

    batches = pd.read_csv(args.data / "x_test_final.csv", usecols=[
        "id", "source", "clean_text", "nrc_V_mean", *[c for c in cols if c != "nrc_V_mean"],
    ], dtype={"id": str, "clean_text": str}, chunksize=2000, keep_default_na=False)
    results = []
    for i, batch in enumerate(batches, start=1):
        results.append(compare_batch(batch, model, calibration, phrase_features))
        if i % 25 == 0:
            print(f"{i * 2000} discours traités", flush=True)
    result = pd.concat(results, ignore_index=True)
    template = pd.read_csv(args.data / "y_test_zero.csv", dtype={"id": str})
    ref = pd.read_csv(args.data / "submission_nrc.csv", dtype={"id": str})
    if not (result.id.equals(template.id) and result.id.equals(ref.id) and result.id.is_unique):
        raise ValueError("Identifiants incompatibles avec le template ou le témoin NRC")
    if not np.array_equal(result[VALENCE], ref[VALENCE]):
        raise ValueError("La valence diffère du témoin NRC")
    fr = result.source.isin(FR)
    if not np.array_equal(result.discours[fr], ref.loc[fr, AROUSAL]):
        raise ValueError("Le témoin français a changé")
    delta = (result.phrases_ponderees - result.discours).abs()
    if not delta[result.phrases <= 1].eq(0).all():
        raise ValueError("Écart sur un témoin français ou sur un discours anglais indivisible")
    for source, group in result.groupby("source"):
        print(f"{source}: {len(group)} discours, {(group.phrases == 1).sum()} monophrases, "
              f"{(group.phrases > 1).sum()} multiphrases, écart absolu moyen "
              f"{delta.loc[group.index].mean():.5f}")
    multi = delta[result.phrases > 1]
    if len(multi):
        print(f"Multiphrases: médiane {multi.median():.5f}, fraction |écart| > 0,05 "
              f"{(multi > .05).mean():.2%}")
    variants = ["discours", "phrases_ponderees"]
    with TemporaryDirectory(dir=args.data) as temp:
        for variant in variants:
            out = result[["id", VALENCE, variant]].rename(columns={variant: AROUSAL})
            if not out.columns.equals(template.columns) or not out.iloc[:, 1:].apply(
                lambda s: s.between(0, 1).all()
            ).all():
                raise ValueError(f"Soumission invalide pour {variant}")
            out.to_csv(Path(temp) / f"submission_emobank_{variant}.csv", index=False)
        for variant in variants:
            name = f"submission_emobank_{variant}.csv"
            (Path(temp) / name).replace(args.data / name)
            print(args.data / name)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
