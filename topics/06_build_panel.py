# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 6 - panel parliament x topic x month.

    python topics/06_build_panel.py

Columns: source, topic, country, month, n, share, emo_<measure> (NaN if n < 20), emo_excl
(UK/US, emotion without the topic's own words, from step 3), trends, press_att, press_tone.
Each variable is also z-scored within source x topic (suffix _z).
Output: topics/data/panel.csv, topics/data/check_06.txt
"""
from __future__ import annotations

import pandas as pd

from common import COUNTRY, DATA, EMOTION, EXTERNAL, LANG, PRECISION_FAIL, TOPICS

MIN_CELL, MIN_MONTHS = 20, 24


def main() -> None:
    d = pd.read_csv(DATA / "corpus_topics.csv", parse_dates=["date"])
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    total = d.groupby(["source", "month"]).size().rename("n_total")
    parts = []
    for t in [*TOPICS, "ai_strict"]:
        g = d[d[t]].groupby(["source", "month"])
        x = g[list(EMOTION.values())].mean()
        x.columns = [f"emo_{k}" for k in EMOTION]
        x["n"] = g.size()
        x = x.join(total, how="right").fillna({"n": 0}).reset_index()
        x["share"] = x["n"] / x["n_total"]
        x.loc[x["n"] < MIN_CELL, [f"emo_{k}" for k in EMOTION]] = float("nan")
        x["topic"] = t
        parts.append(x)
    p = pd.concat(parts)
    p["country"] = p["source"].map(COUNTRY)

    ex = DATA / "emotion_notopicwords.csv"
    if ex.exists():
        e = pd.read_csv(ex)
        e["month"] = pd.to_datetime(e["month"])
        e = e.groupby(["source", "topic", "month"]).agg(emo_excl=("absn_excl", "mean"), n_ex=("id", "size"))
        e.loc[e["n_ex"] < MIN_CELL, "emo_excl"] = float("nan")
        p = p.merge(e[["emo_excl"]].reset_index(), on=["source", "topic", "month"], how="left")
    tr = EXTERNAL / "trends_monthly.csv"
    if tr.exists():
        t = pd.read_csv(tr, parse_dates=["month"])
        p = p.merge(t, on=["topic", "country", "month"], how="left")
    gd = EXTERNAL / "gdelt_monthly.csv"
    if gd.exists():
        g = pd.read_csv(gd, parse_dates=["month"]).rename(columns={"attention": "press_att", "tone": "press_tone"})
        p = p.merge(g[["topic", "country", "month", "press_att", "press_tone"]], on=["topic", "country", "month"],
                    how="left")

    valid = p.groupby(["source", "topic"])["emo_intensity"].transform(lambda s: s.notna().sum())
    p["precision_ok"] = [(LANG[s], t) not in PRECISION_FAIL for s, t in zip(p["source"], p["topic"])]
    p["pair_ok"] = (valid >= MIN_MONTHS) & p["precision_ok"]
    zcols = [c for c in ["share", *[f"emo_{k}" for k in EMOTION], "emo_excl", "trends", "press_att", "press_tone"]
             if c in p]
    for c in zcols:
        p[f"{c}_z"] = p.groupby(["source", "topic"])[c].transform(lambda s: (s - s.mean()) / s.std())
    p = p.sort_values(["source", "topic", "month"])
    p.to_csv(DATA / "panel.csv", index=False)

    cov = p[p.pair_ok].groupby(["topic", "source"])["emo_intensity"].count().unstack()
    lines = [f"panel rows {len(p):,}; usable source x topic pairs: {p[p.pair_ok][['source', 'topic']].drop_duplicates().shape[0]}",
             "valid emotion months per pair:", cov.to_string(), "",
             "external coverage (non-missing months among usable rows):",
             p[p.pair_ok].groupby("source")[[c for c in ["trends", "press_att", "emo_excl"] if c in p]].count().to_string(),
             "", "excluded pairs (< 24 valid months):",
             p[~p.pair_ok][["source", "topic"]].drop_duplicates().to_string(index=False)]
    (DATA / "check_06.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
