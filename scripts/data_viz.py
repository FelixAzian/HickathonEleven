import polars as pl

interventions = pl.scan_csv("sample_x_test.csv")

print(
    interventions
    .group_by("source")
    .agg(pl.len().alias("lignes"))
    .collect()
)