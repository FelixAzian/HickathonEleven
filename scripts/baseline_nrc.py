"""Génère une soumission avec les moyennes lexicales NRC fournies."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import polars as pl


def main():
    data_dir = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=data_dir / "x_test_final.csv")
    parser.add_argument("--output", type=Path, default=data_dir / "submission_nrc.csv")
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.error("Les chemins d'entrée et de sortie doivent être différents.")

    # Le scan conserve les identifiants sous forme de texte, y compris leurs zéros initiaux.
    submission = (
        pl.scan_csv(args.input, infer_schema=False)
        .select(
            "id",
            pl.col("nrc_V_mean").cast(pl.Float64).alias("valence_chunks_weighted_mean"),
            pl.col("nrc_A_mean").cast(pl.Float64).alias("arousal_chunks_weighted_mean"),
        )
        .collect(engine="streaming")
    )

    ids = submission["id"]
    if submission.is_empty() or ids.null_count() or ids.n_unique() != submission.height:
        parser.error("Le CSV doit contenir des identifiants renseignés et uniques.")

    valid_scores = submission.select(
        pl.exclude("id").is_between(0.0, 1.0).fill_null(False).all()
    )
    if not all(valid_scores.row(0)):
        parser.error("Les deux moyennes NRC doivent être renseignées et comprises entre 0 et 1.")

    # Le fichier final est remplacé seulement quand l'écriture se termine.
    with NamedTemporaryFile(dir=args.output.parent, suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        submission.write_csv(temporary_path)
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"{submission.height} prédictions écrites dans {args.output}")


if __name__ == "__main__":
    main()
