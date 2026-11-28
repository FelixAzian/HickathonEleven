"""Compare l'arousal NRC du discours aux deux phrases les plus activantes."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl

from scripts.nrc_arousal import load_arousal_lexicon, score_arousal_chunks


_CHUNK_DTYPE = pl.List(pl.Struct({
    "chunk_index": pl.Int64,
    "text": pl.String,
    "word_count": pl.Int64,
    "nrc_hit_count": pl.Int64,
    "arousal_mean": pl.Float64,
    "high_arousal_fraction": pl.Float64,
}))


def with_arousal_chunks(
    speeches: pl.LazyFrame, *, protect_abbreviations: bool = False
) -> pl.LazyFrame:
    lexicon = load_arousal_lexicon()
    return speeches.with_columns(
        pl.col("clean_text").map_elements(
            lambda speech: score_arousal_chunks(
                speech, lexicon, protect_abbreviations=protect_abbreviations
            ),
            return_dtype=_CHUNK_DTYPE,
            skip_nulls=False,
        ).alias("chunks")
    )


def compare_arousal(input_path: Path, *, protect_abbreviations: bool = False) -> pl.DataFrame:
    return (
        pl.scan_csv(input_path, infer_schema=False)
        .filter(pl.col("source").is_in(["uk_commons", "us_congress"]))
        .select("id", "source", "clean_text", pl.col("nrc_A_mean").cast(pl.Float64))
        .pipe(with_arousal_chunks, protect_abbreviations=protect_abbreviations)
        .select("id", "source", "nrc_A_mean", "chunks")
        .filter(pl.col("chunks").list.len() >= 3)
        .explode("chunks")
        .unnest("chunks")
        .filter(pl.col("nrc_hit_count") >= 3)
        .sort(["id", "arousal_mean", "chunk_index"], descending=[False, True, False])
        .group_by("id")
        .agg(
            pl.first("source"),
            pl.first("nrc_A_mean"),
            pl.col("arousal_mean").head(2).mean().alias("arousal_top2"),
            pl.col("text").head(2).alias("top_chunks"),
        )
        .filter(pl.col("top_chunks").list.len() == 2)
        .with_columns((pl.col("arousal_top2") - pl.col("nrc_A_mean")).alias("delta"))
        .select(
            "id", "source", "nrc_A_mean", "arousal_top2", "delta",
            pl.col("top_chunks").list.first().alias("chunk_1"),
            pl.col("top_chunks").list.last().alias("chunk_2"),
        )
        .sort([pl.col("delta").abs(), pl.col("id")], descending=[True, False])
        .collect(engine="streaming")
    )


def write_analysis_csv(frame: pl.DataFrame, output_path: Path) -> None:
    with NamedTemporaryFile(dir=output_path.parent, suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        frame.write_csv(temporary_path)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "sample_x_test.csv")
    parser.add_argument("--output", type=Path, default=root / "data" / "arousal_top2_analysis.csv")
    parser.add_argument(
        "--protect-abbreviations", action="store_true",
        help="Conserve les abréviations parlementaires courantes et les nombres décimaux.",
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Les chemins d'entrée et de sortie doivent être différents.")

    comparison = compare_arousal(args.input, protect_abbreviations=args.protect_abbreviations)
    write_analysis_csv(comparison, args.output)
    print(f"{comparison.height} discours comparés dans {args.output}")


if __name__ == "__main__":
    main()
