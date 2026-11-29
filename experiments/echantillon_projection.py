"""Tire des discours entiers à annoter en aveugle, dans les quatre parlements."""

from pathlib import Path

import polars as pl

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    pool = (
        pl.scan_csv(DATA / "x_train_final.csv", infer_schema=False)
        .select("id", "source", "clean_text", pl.col("log_n_words").cast(pl.Float64))
        .with_columns((pl.col("log_n_words").exp() - 1).round().alias("words"))
        .filter(pl.col("words").is_between(4, 350))
        .with_columns(pl.col("words").cut([25, 75]).alias("length"))
        .collect(engine="streaming")
        .unique("clean_text", keep="first", maintain_order=True)
    )
    samples = []
    for group in pool.partition_by(["source", "length"], maintain_order=True):
        samples.append(group.sample(n=8, seed=1891))
    sample = pl.concat(samples).sample(fraction=1, shuffle=True, seed=422)
    assert sample.height == 96 and sample["id"].n_unique() == 96
    sample.select("id", "clean_text").write_csv(DATA / "projection_passages.csv")


if __name__ == "__main__":
    main()
