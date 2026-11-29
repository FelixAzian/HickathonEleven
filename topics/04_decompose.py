# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 4 - H1: is emotionality rising because we talk MORE about emotional topics (composition)
or because we talk about topics DIFFERENTLY (within-topic)?

    python topics/04_decompose.py [--measure intensity]

1. Shift-share (Bennet, exact): each speech gets ONE primary topic (highest keyword density,
   'autre' if none). dE = sum_k ds_k * mean(e_k) [composition] + sum_k mean(s_k) * de_k [within].
   First 5 vs last 5 covered years per parliament, plus a year-by-year chained version.
2. Within-topic trends (multi-label topics): monthly topic emotion ~ time (per decade) + calendar
   month FE, HAC(12) SE, Holm over parliaments x topics. UK/US also on the version without the
   topic's own words (step 3) when available.
Outputs: data/decomposition.csv, data/decomposition_yearly.csv, data/within_trends.csv,
         figures/04_decomposition.png, figures/04_within_trend_matrix.png, data/check_04.txt
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from common import DATA, EMOTION, FIGS, LANG, PRECISION_FAIL, TOPICS

MIN_CELL = 20


def bennet(s0, s1, e0, e1) -> tuple[float, float]:
    comp = ((s1 - s0) * (e0 + e1) / 2).sum()
    within = ((s0 + s1) / 2 * (e1 - e0)).sum()
    return comp, within


def primary_topic(d: pd.DataFrame) -> pd.Series:
    dens = d[[f"n_{t}" for t in TOPICS]].div(d["n_words"], axis=0)
    dens.columns = list(TOPICS)
    has = d[list(TOPICS)]
    dens = dens.where(has, 0)
    return dens.idxmax(axis=1).where(has.any(axis=1), "autre")


def shares_means(d: pd.DataFrame, col: str) -> tuple[pd.Series, pd.Series]:
    s = d["ptopic"].value_counts(normalize=True)
    e = d.groupby("ptopic")[col].mean()
    return s, e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", default="intensity", choices=list(EMOTION))
    args = ap.parse_args()
    col = EMOTION[args.measure]
    d = pd.read_csv(DATA / "corpus_topics.csv", parse_dates=["date"])
    d["ptopic"] = primary_topic(d)
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    cats = [*TOPICS, "autre"]

    # ---- 1. shift-share, first 5 vs last 5 years
    rows, yearly = [], []
    for src, g in d.groupby("source"):
        years = sorted(g["year"].unique())
        y0, y1 = years[:5], years[-5:]
        s0, e0 = shares_means(g[g.year.isin(y0)], col)
        s1, e1 = shares_means(g[g.year.isin(y1)], col)
        s0, s1, e0, e1 = (x.reindex(cats).fillna(0) for x in (s0, s1, e0, e1))
        comp, within = bennet(s0, s1, e0, e1)
        dE = g[g.year.isin(y1)][col].mean() - g[g.year.isin(y0)][col].mean()
        rows.append({"source": src, "period0": f"{y0[0]}-{y0[-1]}", "period1": f"{y1[0]}-{y1[-1]}",
                     "E0": g[g.year.isin(y0)][col].mean(), "dE": dE, "composition": comp, "within": within,
                     "check_residual": dE - comp - within})
        # per-topic composition, centred on the overall mean emotion (the uncentred terms mix the
        # level with the share change; the centred ones sum to the same total since sum(ds) = 0)
        ebar = ((e0 + e1) / 2 * (s0 + s1) / 2).sum()
        for k in cats:
            rows[-1][f"comp_{k}"] = (s1[k] - s0[k]) * ((e0[k] + e1[k]) / 2 - ebar)
            rows[-1][f"within_{k}"] = (s0[k] + s1[k]) / 2 * (e1[k] - e0[k])
        # chained year by year
        cum_c = cum_w = 0.0
        for a, b in zip(years[:-1], years[1:]):
            sa, ea = shares_means(g[g.year == a], col)
            sb, eb = shares_means(g[g.year == b], col)
            sa, sb, ea, eb = (x.reindex(cats) for x in (sa, sb, ea, eb))
            ok = ea.notna() & eb.notna()
            c, w = bennet(sa[ok].fillna(0), sb[ok].fillna(0), ea[ok], eb[ok])
            cum_c, cum_w = cum_c + c, cum_w + w
            yearly.append({"source": src, "year": b, "composition_cum": cum_c, "within_cum": cum_w})
    dec = pd.DataFrame(rows)
    dec.to_csv(DATA / "decomposition.csv", index=False)
    yearly = pd.DataFrame(yearly)
    yearly.to_csv(DATA / "decomposition_yearly.csv", index=False)

    # ---- 2. within-topic trends (multi-label)
    excl = None
    p_excl = DATA / "emotion_notopicwords.csv"
    if p_excl.exists():
        excl = pd.read_csv(p_excl)
        excl["month"] = pd.to_datetime(excl["month"])
    trows = []
    for src, g in d.groupby("source"):
        for t in TOPICS:
            x = g[g[t]].groupby("month")[col].agg(["mean", "size"])
            x = x[x["size"] >= MIN_CELL].reset_index()
            if len(x) < 24:
                trows.append({"source": src, "topic": t, "n_months": len(x)})
                continue
            x["t"] = (x["month"] - pd.Timestamp("2000-01-01")).dt.days / 3652.5  # decades
            x["cal"] = x["month"].dt.month.astype(str)
            fit = smf.ols("mean ~ t + C(cal)", data=x).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
            r = {"source": src, "topic": t, "n_months": len(x), "first": x["month"].min().date(),
                 "last": x["month"].max().date(), "slope_per_decade": fit.params["t"],
                 "slope_sd_units": fit.params["t"] / x["mean"].std(), "ci_low": fit.conf_int().loc["t", 0],
                 "ci_high": fit.conf_int().loc["t", 1], "p": fit.pvalues["t"]}
            if excl is not None and src in excl["source"].unique():
                xe = excl[(excl.source == src) & (excl.topic == t)].groupby("month").agg(
                    full=("absn_full", "mean"), ex=("absn_excl", "mean"), n=("id", "size"))
                xe = xe[xe["n"] >= MIN_CELL].reset_index()
                if len(xe) >= 24:
                    xe["t"] = (xe["month"] - pd.Timestamp("2000-01-01")).dt.days / 3652.5
                    xe["cal"] = xe["month"].dt.month.astype(str)
                    fe = smf.ols("ex ~ t + C(cal)", data=xe).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
                    r.update({"slope_excl": fe.params["t"], "p_excl": fe.pvalues["t"],
                              "corr_full_excl": xe["full"].corr(xe["ex"])})
            trows.append(r)
    tr = pd.DataFrame(trows)
    ok = tr["p"].notna()
    tr.loc[ok, "p_holm"] = multipletests(tr.loc[ok, "p"], method="holm")[1]

    def status(r):
        if pd.isna(r.get("p_holm")):
            return "insufficient data"
        if (LANG[r["source"]], r["topic"]) in PRECISION_FAIL:
            return "secondary (topic precision < 80%)"
        if r["p_holm"] >= 0.05:
            return "secondary (n.s. after Holm)"
        if "corr_full_excl" in r and pd.notna(r.get("corr_full_excl")):
            same = np.sign(r["slope_excl"]) == np.sign(r["slope_per_decade"]) and r["p_excl"] < 0.05
            if r["corr_full_excl"] < 0.8 and not same:
                return "secondary (lexical bias)"
        return "main"
    tr["status"] = tr.apply(status, axis=1)
    tr.to_csv(DATA / "within_trends.csv", index=False)

    # ---- figures
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(dec))
    ax.bar(x - 0.2, dec["composition"], 0.4, label="composition (on en parle plus)", color="#7f8c8d")
    ax.bar(x + 0.2, dec["within"], 0.4, label="intra-sujet (on en parle autrement)", color="#c0392b")
    ax.scatter(x, dec["dE"], color="k", zorder=3, label="variation totale")
    ax.set_xticks(x, [f"{s}\n{a} → {b}" for s, a, b in zip(dec.source, dec.period0, dec.period1)], fontsize=8)
    ax.axhline(0, c="k", lw=.6); ax.legend(fontsize=8); ax.set_title(f"Décomposition de la variation d'{args.measure}")
    fig.tight_layout(); fig.savefig(FIGS / "04_decomposition.png", dpi=130); plt.close(fig)

    mat = tr.pivot(index="topic", columns="source", values="slope_sd_units")
    star = tr.pivot(index="topic", columns="source", values="status")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    v = np.nanmax(np.abs(mat.values)) if mat.notna().any().any() else 1
    im = ax.imshow(mat.values, cmap="RdBu_r", vmin=-v, vmax=v)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if pd.notna(mat.values[i, j]):
                ax.text(j, i, f"{mat.values[i, j]:+.2f}{'*' if star.values[i, j] == 'main' else ''}",
                        ha="center", va="center", fontsize=8)
    ax.set_xticks(range(mat.shape[1]), mat.columns, fontsize=8)
    ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=8)
    fig.colorbar(im, label="pente intra-sujet (écarts-types / décennie)")
    ax.set_title(f"Évolution intra-sujet de l'{args.measure} (* = robuste)")
    fig.tight_layout(); fig.savefig(FIGS / "04_within_trend_matrix.png", dpi=130); plt.close(fig)

    lines = ["shift-share (accounting check: residual must be ~0):",
             dec[["source", "period0", "period1", "E0", "dE", "composition", "within", "check_residual"]]
             .round(5).to_string(index=False), "", "within-topic trends:",
             tr.round(4).drop(columns=[c for c in ["first", "last"] if c in tr]).to_string(index=False)]
    (DATA / "check_04.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
