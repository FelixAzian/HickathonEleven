# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 1 - corpus: all 4 parliaments, train + test, cleaned.

    python topics/01_prep_corpus.py

Output (git-ignored): topics/data/corpus.csv, topics/data/check_01.txt
"""
from __future__ import annotations

import pandas as pd

from common import DATA, EMOTION, PROCEDURAL, REPO

COLS = ["id", "clean_text", "date", "source", "nrc_A_mean", *EMOTION.values(),
        "ctx_lexical_emotional_magnitude_mean"]
FILES = [REPO / "data" / "x_train_final.csv", REPO / "data" / "x_test_final.csv"]


def main() -> None:
    out = DATA / "corpus.csv"
    out.unlink(missing_ok=True)
    n_in = n_out = 0
    seen: set = set()
    for f in FILES:
        for c in pd.read_csv(f, usecols=list(dict.fromkeys(COLS)), chunksize=100_000):
            n_in += len(c)
            c["date"] = pd.to_datetime(c["date"], errors="coerce")
            c = c.dropna(subset=["date", "clean_text"])
            c = c[~c["id"].isin(seen)]
            seen.update(c["id"])
            txt = c["clean_text"].astype(str)
            c["n_words"] = txt.str.split().str.len()
            proc = txt.str.contains(PROCEDURAL) & (c["n_words"] < 30)
            c = c[~proc & (c["n_words"] >= 20)]
            c.to_csv(out, mode="a", header=not out.exists(), index=False)
            n_out += len(c)
        print(f"{f.name}: done ({n_in:,} read, {n_out:,} kept)", flush=True)

    meta = pd.read_csv(out, usecols=["date", "source"], parse_dates=["date"])
    tab = pd.crosstab(meta["date"].dt.to_period("M"), meta["source"])
    rng = meta.groupby("source")["date"].agg(["min", "max", "count"])
    lines = [f"read {n_in:,} rows, kept {n_out:,} (>=20 words, non procedural, valid date, unique id)",
             "", rng.to_string(), "",
             "months with < 100 speeches (flagged unreliable), per source:",
             (tab.where(tab > 0) < 100).sum().to_string()]
    (DATA / "check_01.txt").write_text("\n".join(lines), encoding="utf-8")
    tab.to_csv(DATA / "counts_source_month.csv")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
