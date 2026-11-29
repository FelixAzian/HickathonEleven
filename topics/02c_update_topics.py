# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 2 revision after the precision audit (fast path, avoids re-running 02 entirely):
  - re-count the French keywords of the topics whose dictionary changed (climat, securite)
  - apply the revised rule (>= 2 hits, no density rule) to all topics
  - re-check precision of the revised rule on the audited sample (optimistic: same sample)

    python topics/02c_update_topics.py
"""
from __future__ import annotations

import re

import pandas as pd

from common import DATA, TOPICS

CHANGED = ["climat", "securite"]
MIN_HITS = 2


def main() -> None:
    ct = pd.read_csv(DATA / "corpus_topics.csv")
    old = ct[list(TOPICS)].mean()
    new_counts = {}
    for c in pd.read_csv(DATA / "corpus.csv", usecols=["id", "source", "clean_text"], chunksize=200_000):
        c = c[c["source"].isin(["assemblee", "senat"])]
        for t in CHANGED:
            new_counts.setdefault(t, []).append(
                pd.Series(c["clean_text"].astype(str).str.count(TOPICS[t]["fr"], flags=re.I).values, index=c["id"]))
    for t in CHANGED:
        s = pd.concat(new_counts[t])
        fr = ct["source"].isin(["assemblee", "senat"])
        ct.loc[fr, f"n_{t}"] = ct.loc[fr, "id"].map(s).values
    for t in TOPICS:
        ct[t] = ct[f"n_{t}"] >= MIN_HITS
    ct.to_csv(DATA / "corpus_topics.csv", index=False)
    share = pd.DataFrame({"before": old, "after": ct[list(TOPICS)].mean()}).round(4)

    a = pd.read_excel(DATA / "topic_audit.xlsx")
    col = "pertinent (1/0)"
    a[col] = pd.to_numeric(a[col], errors="coerce").clip(upper=1)
    a = a.merge(ct[["id", *[f"n_{t}" for t in TOPICS]]], on="id", how="left")
    a = a[a.topic.isin(TOPICS)].copy()
    a["kept"] = a.apply(lambda r: r[f"n_{r['topic']}"] >= MIN_HITS, axis=1)
    prec = a[a.kept].groupby(["topic", "lang"])[col].agg(["mean", "count"]).round(2)
    lines = ["share of speeches per topic, before/after revision:", share.to_string(), "",
             "precision on the audited sample, revised rule (optimistic: rule chosen on this sample):",
             prec.to_string()]
    (DATA / "check_02c.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
