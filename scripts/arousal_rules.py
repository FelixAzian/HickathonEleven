"""Prépare la soumission arousal par règles lexicales et moyenne pondérée des phrases."""

import argparse
import csv
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from scripts.nrc_arousal import load_arousal_lexicon, weighted_arousal


EN_MODIFIERS = {
    "very": 1.5, "extremely": 1.5, "highly": 1.5, "strongly": 1.5,
    "slightly": 0.5, "somewhat": 0.5, "barely": 0.5,
}
FR_MODIFIERS = {
    "très": 1.5, "extrêmement": 1.5, "fortement": 1.5,
    "légèrement": 0.5, "peu": 0.5, "faiblement": 0.5,
}


def french_lexicon(path: Path, english: dict[str, float]) -> dict[str, float]:
    translations = defaultdict(list)
    member = "NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt"
    with ZipFile(path) as archive, archive.open(member) as file:
        rows = csv.DictReader(TextIOWrapper(file, encoding="utf-8-sig"), delimiter="\t")
        for row in rows:
            french = row["French Word"].strip().casefold()
            score = english.get(row["English Word"].casefold())
            if french and score is not None:
                translations[french].append(score)
    return {term: sum(values) / len(values) for term, values in translations.items()}


def main():
    import polars as pl

    data = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=data / "x_test_final.csv")
    parser.add_argument("--output", type=Path, default=data / "submission_arousal_rules.csv")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Les chemins d’entrée et de sortie doivent être différents.")

    english = load_arousal_lexicon()
    french = french_lexicon(data / "NRC-VAD-Lexicon.zip", english)
    sources = {
        "assemblee": (french, FR_MODIFIERS), "senat": (french, FR_MODIFIERS),
        "uk_commons": (english, EN_MODIFIERS), "us_congress": (english, EN_MODIFIERS),
    }
    inputs = (
        pl.scan_csv(args.input, infer_schema=False)
        .select("id", "source", "clean_text", pl.col("nrc_A_mean", "nrc_V_mean").cast(pl.Float64))
        .collect(engine="streaming")
    )
    result = []
    for source, speech, baseline in inputs.select("source", "clean_text", "nrc_A_mean").iter_rows():
        lexicon, modifiers = sources[source]
        result.append(weighted_arousal(speech or "", lexicon, baseline, modifiers))
    submission = inputs.select(
        "id", pl.col("nrc_V_mean").alias("valence_chunks_weighted_mean"),
        pl.Series("arousal_chunks_weighted_mean", result, dtype=pl.Float64),
    )
    if submission.is_empty() or submission["id"].null_count() or submission["id"].n_unique() != submission.height:
        parser.error("Identifiants vides ou dupliqués.")
    if not all(submission.select(pl.exclude("id").is_between(0, 1).fill_null(False).all()).row(0)):
        parser.error("Score manquant ou hors de [0, 1].")
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        submission.write_csv(temporary)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{submission.height} discours dans {args.output}")


if __name__ == "__main__":
    main()
