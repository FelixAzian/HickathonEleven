# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 16 - who forgets fastest? Attention decay of press, citizens and parliament after a peak
(Downs' issue-attention cycle; exploratory, not pre-registered).

    python topics/16_memory.py

Events: peaks of press attention (GDELT, 2017+) per country x topic: local maxima with z >= 1.5,
at least 12 months apart (highest first), with a full -6..+12 month window.
For each event and actor (press, citizens = Google Trends, each parliament = topic share of speeches),
all series smoothed with a centred 3-month mean (same treatment for everyone, limits noise-driven decay):
  baseline = mean of months -6..-2, peak = max over months -1..+3 (the actor may react later),
  normalised curve = (x - baseline) / (peak - baseline); events where the actor did not rise
  (peak - baseline < 0.5 SD of its series) are counted as 'no reaction'.
  half-life = months after the actor's own peak until the curve falls below 0.5 (capped at 12).
  memory = mean normalised level over months +6..+12 ('what is left after half a year').
Bootstrap over events (2000 draws) for 95% CIs.
Outputs: data/memory_events.csv, data/memory_curves.csv, data/check_16.txt, figures/16_memory.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, FIGS, LANG, PRECISION_FAIL

rng = np.random.default_rng(5)
W0, W1 = -6, 12
EN = {"immigration": "Immigration", "climat": "Climate", "europe": "Europe", "sante": "Health",
      "securite": "Security", "economie": "Economy", "ia_numerique": "Digital & AI"}


def smooth(s: pd.Series) -> pd.Series:
    return s.rolling(3, center=True, min_periods=2).mean()


def peaks(s: pd.Series) -> list[pd.Timestamp]:
    z = (s - s.mean()) / s.std()
    cand = z[(z >= 1.5) & (z >= z.shift(1)) & (z >= z.shift(-1))].sort_values(ascending=False)
    chosen = []
    for t in cand.index:
        if all(abs((t - c).days) > 365 for c in chosen):
            chosen.append(t)
    return chosen


def curve(s: pd.Series, t0: pd.Timestamp):
    idx = pd.date_range(t0 + pd.DateOffset(months=W0), t0 + pd.DateOffset(months=W1), freq="MS")
    v = s.reindex(idx)
    if v.isna().sum() > 3:
        return None
    v = v.interpolate(limit_direction="both").to_numpy()
    rel = np.arange(W0, W1 + 1)
    base = v[(rel >= -6) & (rel <= -2)].mean()
    win = (rel >= -1) & (rel <= 3)
    k = np.argmax(np.where(win, v, -np.inf))
    rise = v[k] - base
    if rise < 0.5 * s.std():
        return {"reacted": False}
    n = (v - base) / rise
    after = n[k:]
    below = np.where(after < 0.5)[0]
    return {"reacted": True, "curve": n, "peak_month": int(rel[k]),
            "half_life": int(below[0]) if len(below) else 12, "memory": float(n[rel >= 6].mean())}


def main() -> None:
    p = pd.read_csv(DATA / "panel.csv", parse_dates=["month"])
    p = p[(p.topic != "ai_strict")]
    p = p[[(LANG[s], t) not in PRECISION_FAIL for s, t in zip(p.source, p.topic)]]
    rows, curves = [], []
    for (country, topic), g in p.groupby(["country", "topic"]):
        press = smooth(g.drop_duplicates("month").set_index("month")["press_att"].dropna())
        trends = smooth(g.drop_duplicates("month").set_index("month")["trends"].dropna())
        if len(press) < 36:
            continue
        for t0 in peaks(press):
            actors = {"Press": press, "Citizens": trends}
            for src, gs in g.groupby("source"):
                sh = gs.set_index("month")["share"]
                sh = sh.reindex(pd.date_range(sh.index.min(), sh.index.max(), freq="MS"))
                actors[f"Parliament|{src}"] = smooth(sh.interpolate(limit=2))
            for a, s in actors.items():
                if s.dropna().empty:
                    continue
                c = curve(s.dropna(), t0)
                if c is None:
                    continue
                actor = a.split("|")[0]
                rows.append({"country": country, "topic": topic, "event": t0.strftime("%Y-%m"), "actor": actor,
                             "series": a, "reacted": c["reacted"], "peak_month": c.get("peak_month"),
                             "half_life": c.get("half_life"), "memory": c.get("memory")})
                if c["reacted"]:
                    curves.append(pd.DataFrame({"actor": actor, "rel": np.arange(W0, W1 + 1), "v": c["curve"],
                                                "event": f"{country}|{topic}|{t0:%Y-%m}|{a}"}))
    ev = pd.DataFrame(rows)
    ev.to_csv(DATA / "memory_events.csv", index=False)
    cv = pd.concat(curves)
    lines = [f"events (press peaks): {ev[ev.actor == 'Press'].shape[0]} | country x topic: "
             f"{ev[['country', 'topic']].drop_duplicates().shape[0]}",
             "reaction rate by actor:", ev.groupby("actor")["reacted"].agg(["mean", "size"]).round(2).to_string(), ""]
    summ = []
    for a, g in ev[ev.reacted].groupby("actor"):
        bs_h = [g["half_life"].sample(len(g), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
        bs_m = [g["memory"].sample(len(g), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
        summ.append({"actor": a, "n": len(g), "half_life_mean": g["half_life"].mean(),
                     "hl_lo": np.quantile(bs_h, .025), "hl_hi": np.quantile(bs_h, .975),
                     "half_life_median": g["half_life"].median(), "memory_6_12": g["memory"].mean(),
                     "mem_lo": np.quantile(bs_m, .025), "mem_hi": np.quantile(bs_m, .975),
                     "peak_month_median": g["peak_month"].median()})
    sm = pd.DataFrame(summ)
    # paired comparison parliament vs press on the same events
    pv = ev[ev.reacted].pivot_table(index=["country", "topic", "event"], columns="actor", values="half_life")
    lines += ["summary (reacting events):", sm.round(2).to_string(index=False), ""]
    for other in ["Press", "Citizens"]:
        if {"Parliament", other} <= set(pv.columns):
            d = (pv["Parliament"] - pv[other]).dropna()
            bs = [d.sample(len(d), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
            lines.append(f"paired half-life Parliament - {other}: {d.mean():+.2f} months "
                         f"[{np.quantile(bs, .025):+.2f}; {np.quantile(bs, .975):+.2f}], n = {len(d)} events")
    mc = cv.groupby(["actor", "rel"])["v"].agg(["mean", "count", "sem"]).reset_index()
    mc.to_csv(DATA / "memory_curves.csv", index=False)
    (DATA / "check_16.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    col = {"Press": "#3567b0", "Citizens": "#c27c1e", "Parliament": "#c2412d"}
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for a in ["Press", "Citizens", "Parliament"]:
        x = mc[mc.actor == a]
        ax.fill_between(x.rel, x["mean"] - 1.96 * x["sem"], x["mean"] + 1.96 * x["sem"], color=col[a], alpha=.12)
        hl = sm.set_index("actor").loc[a]
        ax.plot(x.rel, x["mean"], color=col[a], lw=2.6,
                label=f"{a}: half-life {hl['half_life_mean']:.1f} months (n = {int(hl['n'])})")
    ax.axhline(0, color="#9aa3b2", lw=.8); ax.axhline(.5, color="#9aa3b2", lw=.8, ls=":")
    ax.axvline(0, color="#1b2230", lw=1, ls=(0, (4, 3)))
    ax.text(0.2, 1.05, "press peak", fontsize=8, color="#1b2230")
    ax.set_xlabel("months from the press attention peak"); ax.set_ylabel("attention (0 = before, 1 = own peak)")
    ax.set_title("Who forgets fastest? Attention after a news peak", fontsize=12, fontweight="bold", loc="left")
    ax.legend(fontsize=9, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "16_memory.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
