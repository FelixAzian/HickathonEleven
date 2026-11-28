# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Extract UK Commons speeches (study window) from the contest files.

    python opinion/prep_speeches.py [--files data/x_train_final.csv data/x_test_final.csv]

Output (git-ignored, contest data derivative): opinion/data/speeches_uk.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

from common import DATA, END, PROCEDURAL, REPO, START

COLS = ["id", "clean_text", "date", "source", "nrc_V_mean", "nrc_A_mean",
        "ctx_high_arousal_fraction"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=[str(REPO / "data" / "x_train_final.csv"),
                                                   str(REPO / "data" / "x_test_final.csv")])
    args = ap.parse_args()
    parts = []
    for f in args.files:
        for c in pd.read_csv(f, usecols=COLS, chunksize=100_000):
            c = c[c["source"] == "uk_commons"]
            c = c[(c["date"] >= START) & (c["date"] <= END)]
            parts.append(c)
        print(f"{f}: done", flush=True)
    df = pd.concat(parts).drop_duplicates("id")
    df["n_words"] = df["clean_text"].astype(str).str.split().str.len()
    df["procedural"] = df["clean_text"].astype(str).str.contains(PROCEDURAL) & (df["n_words"] < 30)
    df.to_csv(DATA / "speeches_uk.csv", index=False)
    print(len(df), "speeches;", int((~df.procedural & (df.n_words >= 20)).sum()), "kept (>=20 words, non procedural)")


if __name__ == "__main__":
    main()
