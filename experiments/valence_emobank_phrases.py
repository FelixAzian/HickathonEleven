"""Prépare une soumission valence par phrases, pondérées en nombre de mots."""

import argparse
import csv
import re
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.arousal_emobank import charger_vad, fit_emobank
from experiments.arousal_emobank_transfert import AROUSAL, DATA, EN, FR, predict
from scripts.arousal_rules import french_lexicon
from scripts.nrc_arousal import _WORD, _TOKEN, _split_chunks, _matched_terms


VALENCE = "valence_chunks_weighted_mean"
BOUNDARY = re.compile(
    r"(?i:\b(?:m|mm|mme|mmes|mlle|mlles|dr|pr|art|al)\.)(?=[ \t]+\S)"
    r"|(?<=\d)\.(?=\d)|(?P<end>[.!?\n]+[»”\"]*)"
)
DATA = Path(__file__).resolve().parents[1] / "data"


def french_valence_lexicon(path, english_valence):
    translations = defaultdict(list)
    member = "NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt"
    with ZipFile(path) as archive, archive.open(member) as file:
        rows = csv.DictReader(TextIOWrapper(file, encoding="utf-8-sig"), delimiter="\t")
        for row in rows:
            term = row["French Word"].strip().casefold()
            score = english_valence.get(row["English Word"].casefold())
            if term and score is not None:
                translations[term].append(score)
    return {term: sum(scores) / len(scores) for term, scores in translations.items()}


def phrases(text, english):
    if english:
        parts = _split_chunks(text, protect_abbreviations=True)
    else:
        start, parts = 0, []
        for match in BOUNDARY.finditer(text):
            if match.lastgroup == "end":
                parts.append(text[start:match.end()])
                start = match.end()
        parts.append(text[start:])
    return [(part.strip(), len(_WORD.findall(part))) for part in parts
            if _WORD.search(part)]


def valence_score(text, lexicon):
    tokens = _TOKEN.findall(text.casefold())
    scores = []
    for start, size, score in _matched_terms(tokens, lexicon):
        scores.extend([score] * size)
    return sum(scores) / len(scores) if scores else 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("emobank", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    data = args.data
    model, calibration = fit_emobank(args.emobank, charger_vad())
    english_valence = model.feature_names_in_
    vocab = charger_vad()[1]
    french = french_valence_lexicon(data / "NRC-VAD-Lexicon.zip", vocab)
    base_path = data / "submission_emobank_en_phrases_fr_discours.csv"
    base = pd.read_csv(base_path, dtype={"id": str}, float_precision="round_trip")
    template = pd.read_csv(data / "y_test_zero.csv", dtype={"id": str}, float_precision="round_trip")
    if not (base.columns.equals(template.columns) and base.id.equals(template.id) and base.id.is_unique):
        raise ValueError("Le fichier arousal ne correspond pas au template")

    # NRC moyen par chunks, pondéré en nombre de mots, comme score de valence.
    # Les phrases ont leur valence humaine NRC, pas le modèle EmoBank entraîné sur A.
    lexicons = {"en": vocab, "fr": french}
    scores = np.empty(len(base))
    offset = 0
    for batch in pd.read_csv(data / "x_test_final.csv", chunksize=3000,
                             usecols=["id", "source", "clean_text", "nrc_V_mean"],
                             dtype={"id": str, "clean_text": str}, keep_default_na=False):
        expected = base.iloc[offset:offset + len(batch)]
        if not (batch.id.equals(expected.id) and batch.source.isin(EN | FR).all()):
            raise ValueError("Désalignement avec le CSV de référence")
        if not np.array_equal(batch.nrc_V_mean, expected["valence_chunks_weighted_mean"]):
            raise ValueError("La feature NRC de valence diffère du CSV de référence")
        for i, row in enumerate(batch.itertuples(index=False)):
            key = "en" if row.source in EN else "fr"
            chunks = phrases(row.clean_text or "", key == "en")
            total = sum(weight for _, weight in chunks)
            scores[offset + i] = (
                sum(weight * valence_score(part, lexicons[key]) for part, weight in chunks) / total
                if total else row.nrc_V_mean
            )
        offset += len(batch)
        if offset % 60000 == 0:
            print(f"{offset} discours", flush=True)
    if offset != len(base) or not np.all(np.isfinite(scores)) or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Scores de valence invalides ou test incomplet")
    output = base.copy()
    output[VALENCE] = scores
    destination = data / "submission_nrc_valence_phrases_emobank_arousal.csv"
    with TemporaryDirectory(dir=data) as temp:
        staging = Path(temp) / destination.name
        output.to_csv(staging, index=False)
        staging.replace(destination)
    print(f"{len(output)} discours. Arousal conservé. Valence pondérée par mots: {destination}")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
