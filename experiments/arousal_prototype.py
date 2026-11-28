"""Produit une ligne par phrase et vérifie la moyenne NRC sur 20 discours."""

import argparse
from pathlib import Path

import polars as pl

from experiments.arousal_chunks import with_arousal_chunks, write_analysis_csv


def build_prototype(input_path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    speeches = (
        pl.scan_csv(input_path, infer_schema=False)
        .filter(pl.col("source").is_in(["uk_commons", "us_congress"]))
        .select("id", "source", "clean_text", pl.col("log_n_sentences", "nrc_A_mean").cast(pl.Float64))
        .with_columns(
            (pl.col("log_n_sentences").exp().round().cast(pl.Int64) - 1).alias("expected_sentences")
        )
        .filter(pl.col("expected_sentences") >= 3)
        .group_by("source", maintain_order=True).head(10)
        .collect(engine="streaming")
    )
    if speeches.height != 20:
        raise ValueError("Il faut au moins dix discours de trois phrases par source anglophone.")

    phrases = (
        with_arousal_chunks(speeches.lazy())
        .explode("chunks")
        .unnest("chunks")
        .rename({"text": "chunk_text"})
        .sort(["source", "id", "chunk_index"])
        .collect()
    )
    checks = (
        phrases.group_by("id")
        .agg(
            pl.first("source"),
            pl.first("expected_sentences"),
            pl.len().alias("observed_sentences"),
            pl.first("nrc_A_mean"),
            pl.col("nrc_hit_count").sum().alias("total_hits"),
            (pl.col("arousal_mean") * pl.col("nrc_hit_count")).sum().alias("sum_arousal"),
        )
        .with_columns(
            pl.when(pl.col("total_hits") > 0)
            .then(pl.col("sum_arousal") / pl.col("total_hits"))
            .otherwise(0.5)
            .alias("reconstructed_arousal")
        )
        .with_columns((pl.col("reconstructed_arousal") - pl.col("nrc_A_mean")).abs().alias("abs_error"))
        .sort(["source", "id"])
    )
    return phrases, checks


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "sample_x_test.csv")
    parser.add_argument("--output", type=Path, default=root / "data" / "arousal_prototype_phrases.csv")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Les chemins d'entrée et de sortie doivent être différents.")

    phrases, checks = build_prototype(args.input)
    write_analysis_csv(phrases, args.output)
    sentence_matches = (checks["expected_sentences"] == checks["observed_sentences"]).sum()
    arousal_matches = (checks["abs_error"] <= 1e-6).sum()
    print(f"{phrases.height} phrases pour {checks.height} discours dans {args.output}")
    print(f"Nombre de phrases reproduit pour {sentence_matches}/{checks.height} discours")
    print(f"Arousal NRC reproduit à 1e-6 près pour {arousal_matches}/{checks.height} discours")
    print(f"Écart maximal sur l'arousal {checks['abs_error'].max():.3g}")


if __name__ == "__main__":
    main()
