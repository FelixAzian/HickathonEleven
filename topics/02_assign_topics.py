# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 2 - topic assignment with FR/EN keyword dictionaries (common.TOPICS).

    python topics/02_assign_topics.py

A topic is assigned if keyword hits >= 2 or >= 1 per 100 words (multi-label). ai_strict: >= 1 hit.
Outputs (git-ignored):
    topics/data/corpus_topics.csv   one row per speech, no text (flags + emotion measures)
    topics/data/topic_audit.csv     25 random speeches per topic x language, to annotate (precision gate)
    topics/data/check_02.txt        volumes, shares, expected peaks
    topics/figures/02_topic_shares.png
"""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import AI_STRICT, DATA, FIGS, LANG, TOPICS

N_AUDIT = 25
MIN_HITS = 2
rng = np.random.default_rng(0)


def main() -> None:
    out = DATA / "corpus_topics.csv"
    out.unlink(missing_ok=True)
    audit = []
    for c in pd.read_csv(DATA / "corpus.csv", chunksize=100_000):
        c["lang"] = c["source"].map(LANG)
        txt = c["clean_text"].astype(str)
        for lang in ["fr", "en"]:
            m = c["lang"] == lang
            for t, pats in TOPICS.items():
                c.loc[m, f"n_{t}"] = txt[m].str.count(pats[lang], flags=re.I)
            c.loc[m, "n_ai_strict"] = txt[m].str.count(AI_STRICT[lang], flags=re.I)
        for t in TOPICS:
            # rule revised after the precision audit (deviation, see RESULTS.md): >= 2 hits only;
            # the '>= 1 per 100 words' density rule let single passing mentions in short speeches in
            c[t] = c[f"n_{t}"] >= MIN_HITS
        c["ai_strict"] = c["n_ai_strict"] >= 1
        # audit candidates: random key, keep the best keys later
        for t in [*TOPICS, "ai_strict"]:
            s = c[c[t]].assign(topic=t, key=lambda d: rng.random(len(d)))
            audit.append(s.nsmallest(N_AUDIT * 2, "key")[["id", "source", "lang", "date", "topic", "key",
                                                          "clean_text"]])
        c.drop(columns=["clean_text"]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{len(c):,} rows processed", flush=True)

    a = pd.concat(audit)
    a = a.sort_values("key").groupby(["topic", "lang"]).head(N_AUDIT).drop(columns="key")
    a["clean_text"] = a["clean_text"].str.slice(0, 800)
    a["pertinent (1/0)"] = ""
    a.sort_values(["topic", "lang"]).to_csv(DATA / "topic_audit.csv", index=False, encoding="utf-8-sig")

    d = pd.read_csv(out, parse_dates=["date"])
    topics = [*TOPICS, "ai_strict"]
    share = d.groupby("source")[topics].mean().T.round(3)
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    cells = {t: (d[d[t]].groupby(["source", "month"]).size() >= 20).groupby("source").sum() for t in topics}
    cells = pd.DataFrame(cells).T
    months = d.groupby("source")["month"].nunique()
    peaks = []
    for t, src, start, end in [("sante", "assemblee", "2020-03", "2020-06"), ("sante", "us_congress", "2020-03", "2020-06"),
                               ("immigration", "assemblee", "2015-09", "2016-03"), ("europe", "uk_commons", "2016-06", "2019-12"),
                               ("ai_strict", "senat", "2023-01", "2024-12")]:
        x = d[d.source == src]
        inside = x[(x.month >= start) & (x.month <= end)][t].mean()
        peaks.append(f"{t:12s} {src:12s} {start}..{end}: share {inside:.3f} vs overall {x[t].mean():.3f} "
                     f"-> {'OK' if inside > x[t].mean() else 'CHECK'}")
    lines = ["share of speeches per topic (multi-label):", share.to_string(), "",
             "months with >= 20 speeches on the topic (cells usable), out of:", months.to_string(), cells.to_string(), "",
             "expected peaks:", *peaks]
    (DATA / "check_02.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    fig, axes = plt.subplots(len(TOPICS), 1, figsize=(12, 2.1 * len(TOPICS)), sharex=True)
    q = d.assign(q=d["date"].dt.to_period("Q").dt.to_timestamp()).groupby(["q", "source"])[list(TOPICS)].mean()
    for ax, t in zip(axes, TOPICS):
        q[t].unstack().plot(ax=ax, lw=1.2, legend=(t == list(TOPICS)[0]))
        ax.set_ylabel(t, rotation=0, ha="right", fontsize=9)
    axes[0].legend(fontsize=7, ncol=4)
    fig.suptitle("Part des discours par sujet (trimestriel)")
    fig.tight_layout()
    fig.savefig(FIGS / "02_topic_shares.png", dpi=120)


if __name__ == "__main__":
    main()
