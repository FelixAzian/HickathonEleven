# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 3 - lexical-bias gate: is a topic's emotionality driven by the topic's own vocabulary?

    python topics/03_lexical_check.py [--max-per-cell 200]

For UK/US (English text), topic speeches are re-scored with the NRC instrument (opinion/nrc.py)
twice: all words, and excluding the topic's own keywords. Monthly series are compared.
Gate (pre-registered): correlation >= .8 per parliament x topic.
Outputs: topics/data/emotion_notopicwords.csv (id, topic, absn_full, absn_excl), check_03.txt
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from common import DATA, TOPICS
from nrc import score_frame

rng = np.random.default_rng(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-cell", type=int, default=200, help="speeches per source x topic x month")
    args = ap.parse_args()
    meta = pd.read_csv(DATA / "corpus_topics.csv", usecols=["id", "date", "source", *TOPICS])
    meta = meta[meta["source"].isin(["uk_commons", "us_congress"])]
    meta["month"] = meta["date"].str.slice(0, 7)
    # bounded sample per cell (keeps run time reasonable, unbiased within cell)
    long = meta.melt(id_vars=["id", "source", "month"], value_vars=list(TOPICS), var_name="topic")
    long = long[long["value"]].assign(r=lambda d: rng.random(len(d)))
    long = long.sort_values("r").groupby(["source", "topic", "month"]).head(args.max_per_cell)
    texts = {}
    for c in pd.read_csv(DATA / "corpus.csv", usecols=["id", "clean_text"], chunksize=200_000):
        c = c[c["id"].isin(long["id"])]
        texts.update(zip(c["id"], c["clean_text"]))
    rows = []
    for t in TOPICS:
        sub = long[long["topic"] == t].copy()
        tx = sub["id"].map(texts)
        excl = re.compile(TOPICS[t]["en"], re.I)
        sub["absn_full"] = score_frame(tx)["V_abs_neutral"].values
        sub["absn_excl"] = score_frame(tx, exclude=excl)["V_abs_neutral"].values
        rows.append(sub)
        print(f"{t}: {len(sub):,} speeches scored", flush=True)
    res = pd.concat(rows).drop(columns=["value", "r"])
    res.to_csv(DATA / "emotion_notopicwords.csv", index=False)
    m = res.groupby(["source", "topic", "month"]).agg(full=("absn_full", "mean"), excl=("absn_excl", "mean"),
                                                      n=("id", "size"))
    m = m[m["n"] >= 20]
    corr = m.groupby(["source", "topic"]).apply(lambda d: d["full"].corr(d["excl"])).unstack().round(3)
    lines = ["monthly correlation, emotion (intensity) with vs without the topic's own keywords (gate >= .8):",
             corr.to_string(), "", "pass:", (corr >= 0.8).to_string()]
    (DATA / "check_03.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
