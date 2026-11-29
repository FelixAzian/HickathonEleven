# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 8 - H4: the ChatGPT shock (30/11/2022) as a natural experiment on the AI topic.

    python topics/08_ai_case.py

For Assemblee, Senat, US Congress (UK corpus ends in 2019):
  - monthly share of AI speeches (ai_strict), public attention (Trends AI), press attention (GDELT)
  - z-scores vs the 12 months before Nov 2022; first month with z > 2 (order of reaction)
  - event effect on the parliamentary share vs 500 random placebo months (2008-2021)
  - quarterly emotion (intensity) of AI speeches; descriptive only if < 20 speeches / quarter
Outputs: data/ai_case.csv, data/ai_order.csv, figures/08_chatgpt.png, data/check_08.txt
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import COUNTRY, DATA, EMOTION, EXTERNAL, FIGS

EVENT = pd.Timestamp("2022-11-01")
SOURCES = ["assemblee", "senat", "us_congress"]
LABEL = {"assemblee": "Assemblée nationale", "senat": "Sénat", "us_congress": "US Congress"}
rng = np.random.default_rng(0)


def z_vs_baseline(s: pd.Series, at: pd.Timestamp, base=12) -> pd.Series:
    b = s[(s.index >= at - pd.DateOffset(months=base)) & (s.index < at)]
    return (s - b.mean()) / (b.std() if b.std() > 0 else np.nan)


def event_stat(s: pd.Series, at: pd.Timestamp) -> float:
    z = z_vs_baseline(s, at)
    post = z[(z.index >= at) & (z.index < at + pd.DateOffset(months=6))]
    return post.mean() if len(post) >= 4 else np.nan


def main() -> None:
    d = pd.read_csv(DATA / "corpus_topics.csv", parse_dates=["date"],
                    usecols=["date", "source", "ai_strict", EMOTION["intensity"]])
    d = d[d.source.isin(SOURCES)]
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    m = d.groupby(["source", "month"]).agg(n=("ai_strict", "size"), n_ai=("ai_strict", "sum"))
    m["share_ai"] = m["n_ai"] / m["n"]
    m = m.reset_index()
    m["country"] = m["source"].map(COUNTRY)
    tr, gd = EXTERNAL / "trends_monthly.csv", EXTERNAL / "gdelt_monthly.csv"
    if tr.exists():
        t = pd.read_csv(tr, parse_dates=["month"])
        m = m.merge(t[t.topic == "ai_strict"][["country", "month", "trends"]], on=["country", "month"], how="left")
    if gd.exists():
        g = pd.read_csv(gd, parse_dates=["month"])
        m = m.merge(g[g.topic == "ai_strict"][["country", "month", "attention"]].rename(columns={"attention": "press"}),
                    on=["country", "month"], how="left")
    m.to_csv(DATA / "ai_case.csv", index=False)

    series = [c for c in ["share_ai", "trends", "press"] if c in m]
    order, lines = [], []
    fig, axes = plt.subplots(len(SOURCES), 1, figsize=(11, 3 * len(SOURCES)), sharex=True)
    for ax, src in zip(axes, SOURCES):
        x = m[m.source == src].set_index("month").sort_index()
        x = x[x.index >= "2019-01-01"]
        for c, col in zip(series, ["#c0392b", "#1f4e9c", "#7f8c8d"]):
            if x[c].notna().sum() < 12:
                continue
            z = z_vs_baseline(x[c], EVENT)
            ax.plot(z.index, z, color=col, label={"share_ai": "part des discours IA (parlement)",
                                                  "trends": "attention citoyenne (Trends)",
                                                  "press": "attention presse (GDELT)"}[c])
            after = z[(z.index >= "2022-06-01") & (z > 2)]
            order.append({"source": src, "series": c, "first_month_z_gt_2": after.index.min()})
        ax.axvline(EVENT, c="k", ls=":"); ax.axhline(2, c="0.7", lw=.6)
        ax.set_title(LABEL[src], fontsize=10); ax.set_ylabel("z (base : 12 mois avant)")
        # event effect on parliamentary share vs random placebo months
        full = m[m.source == src].set_index("month").sort_index()["share_ai"]
        stat = event_stat(full, EVENT)
        pool = [t for t in full.index if pd.Timestamp("2008-01-01") <= t <= pd.Timestamp("2021-06-01")
                and t >= full.index.min() + pd.DateOffset(months=12)]
        null = np.array([event_stat(full, pd.Timestamp(t)) for t in rng.choice(pool, size=min(500, len(pool)))])
        p = float(np.nanmean(null >= stat))
        q = d[(d.source == src) & d.ai_strict].assign(q=lambda z: z["date"].dt.to_period("Q"))
        qn = q.groupby("q")[EMOTION["intensity"]].agg(["mean", "size"])
        qn = qn[qn.index >= pd.Period("2019Q1")]
        lines.append(f"{LABEL[src]}: AI-share event stat (mean z, 6 months) = {stat:.2f}, placebo p = {p:.3f}; "
                     f"AI speeches per quarter since 2019: median {qn['size'].median():.0f}, "
                     f"min {qn['size'].min()}, quarters >= 20: {(qn['size'] >= 20).sum()}/{len(qn)}")
        lines.append("   intensity of AI speeches per quarter (n>=20 only):\n" +
                     qn[qn['size'] >= 20].round(4).to_string())
    axes[0].legend(fontsize=8)
    fig.suptitle("Choc ChatGPT (nov. 2022) : qui réagit, et quand ?")
    fig.tight_layout(); fig.savefig(FIGS / "08_chatgpt.png", dpi=130); plt.close(fig)
    od = pd.DataFrame(order)
    od.to_csv(DATA / "ai_order.csv", index=False)
    txt = "\n".join(lines) + "\n\norder of reaction (first month with z > 2 from 2022-06):\n" + od.to_string(index=False)
    (DATA / "check_08.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
