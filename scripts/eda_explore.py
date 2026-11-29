"""Exploratory analysis of the Hi!ckathon #7 parliamentary-speech dataset.

Usage
-----
    python eda/eda_explore.py --x PATH_TO_X.csv --dict PATH_TO_DICTIONARY.csv \
        [--y PATH_TO_Y.csv] [--out eda/figures] [--max-rows 300000]

Produces figures + CSV tables in --out:
    01_counts_source_year.png       corpus coverage per parliament and year
    02_length_procedural.png        speech-length distribution, share of short/procedural turns
    03_feature_health.csv           missing / constant / fallback values, per source
    04_source_effect_size.csv       how much each feature is explained by the parliament (eta^2)
    05_pca_family_variance.png      explained variance of a PCA per feature family
    06_pca_scatter_*.png            2D PCA colored by source and by year
    07_trend_<target>.png           monthly trends per parliament, under several filters
    08_sensitivity.csv              trend slope per parliament x filter x emotion measure

If --y is given (train labels), valence/arousal targets are used as emotion
measures; otherwise lexicon proxies from the feature set are used.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

META = ["id", "clean_text", "date", "source"]
SOURCE_COLORS = {"assemblee": "#1f4e9c", "senat": "#7aa6e0",
                 "uk_commons": "#c0392b", "us_congress": "#e69f00"}
# Families computed on the English translation -> comparable across parliaments.
TRANSLATED_FAMILIES = ["B", "D", "E", "G", "H", "I"]
PROXY_TARGETS = ["nrc_V_mean", "nrc_A_mean", "ctx_high_arousal_fraction",
                 "ctx_lexical_emotional_magnitude_mean"]
PROCEDURAL = re.compile(
    r"avis (du|de la)|la parole est|défendu|^(très )?favorable|défavorable|adopté|retiré|"
    r"amendement n|give way|i yield|reserve the balance|séance est (suspendue|levée|reprise)|"
    r"explication de vote|point of order|ask unanimous consent|"
    # UK Commons
    r"beg to move|not moved|departmental responsibilities|(answer|reply) (that )?I gave|"
    r"business for (next|the coming) week|"
    # US Congress
    r"\byield\b|absence of a quorum|cloture|yeas and nays|move to proceed|"
    r"reconsider the vote|legislative session|necessarily absent|"
    r"rescind the quorum|without objection|so ordered|recorded vote|offer an amendment|"
    r"amendment to the desk|do now adjourn|right to object|^(Mr|Mrs|Ms)\.? [A-Z' -]+\. I object", re.I)


# --------------------------------------------------------------------------- loading
def read_sampled_csv(path: str, max_rows: int | None, chunksize: int = 50_000) -> pd.DataFrame:
    """Read a (possibly multi-GB) CSV chunk by chunk, keeping a uniform random sample of
    about `max_rows` rows so memory stays bounded."""
    if not max_rows:
        return pd.read_csv(path, low_memory=False)
    with open(path, "rb") as f:  # estimate the row count from the first 2,000 lines
        head = [f.readline() for _ in range(2001)]
    bytes_per_row = sum(map(len, head[1:])) / max(len(head) - 1, 1)
    est_rows = Path(path).stat().st_size / bytes_per_row
    frac = min(1.0, max_rows / est_rows)
    print(f"~{est_rows:,.0f} rows estimated -> sampling {frac:.1%}")
    rng = np.random.default_rng(0)
    parts = [c[rng.random(len(c)) < frac]
             for c in pd.read_csv(path, chunksize=chunksize, low_memory=False)]
    return pd.concat(parts, ignore_index=True)


def load_data(x_path: str, dict_path: str, y_path: str | None, max_rows: int | None):
    """Load features (+ optional labels) and the feature dictionary."""
    df = read_sampled_csv(x_path, max_rows)
    dico = pd.read_csv(dict_path)
    targets = []
    if y_path:
        y = pd.read_csv(y_path)
        targets = [c for c in y.columns if c != "id"]
        if (y[targets] != 0).any().any():  # ignore all-zero submission templates
            df = df.merge(y, on="id", how="left")
        else:
            print("y file is all zeros (submission template) -> using lexicon proxies")
            targets = []
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["n_words"] = df["clean_text"].astype(str).str.split().str.len()
    df["procedural"] = df["clean_text"].astype(str).str.contains(PROCEDURAL) & (df["n_words"] < 30)
    df = df.copy()
    family = {c: f for c, f in zip(dico["Exact column"], dico["Family"]) if c in df.columns}
    return df, family, (targets or [t for t in PROXY_TARGETS if t in df.columns])


# --------------------------------------------------------------------------- overview
def plot_coverage(df: pd.DataFrame, out: Path) -> None:
    """Number of speeches per parliament and year."""
    tab = pd.crosstab(df["year"], df["source"])
    ax = tab.plot(figsize=(11, 4), color=[SOURCE_COLORS.get(c) for c in tab.columns])
    ax.set(title="Speeches per year", ylabel="count")
    plt.tight_layout(); plt.savefig(out / "01_counts_source_year.png", dpi=120); plt.close()
    tab.to_csv(out / "01_counts_source_year.csv")


def plot_length(df: pd.DataFrame, out: Path) -> None:
    """Length distribution and share of short / procedural turns per parliament."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for s, g in df.groupby("source"):
        axes[0].hist(np.log10(g["n_words"].clip(lower=1)), bins=50, histtype="step",
                     density=True, label=s, color=SOURCE_COLORS.get(s))
    axes[0].set(title="log10(words) per speech", xlabel="log10 words"); axes[0].legend()
    share = df.assign(short=df["n_words"] < 10).groupby(["year", "source"])[["short", "procedural"]].mean()
    for s in df["source"].unique():
        sub = share.xs(s, level="source")
        axes[1].plot(sub.index, sub["short"], color=SOURCE_COLORS.get(s), label=f"{s} <10 words")
        axes[1].plot(sub.index, sub["procedural"], color=SOURCE_COLORS.get(s), ls=":")
    axes[1].set(title="Share short (solid) / procedural (dotted)"); axes[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(out / "02_length_procedural.png", dpi=120); plt.close()


# --------------------------------------------------------------------------- feature health
def feature_health(df: pd.DataFrame, family: dict, out: Path) -> pd.DataFrame:
    """Per feature and source: missing share, share of zeros, std, most frequent value share."""
    rows = []
    for col, fam in family.items():
        for s, g in df.groupby("source"):
            v = g[col]
            rows.append({"feature": col, "family": fam, "source": s,
                         "missing": v.isna().mean(), "zero_share": (v == 0).mean(),
                         "mode_share": v.value_counts(normalize=True, dropna=False).iloc[0],
                         "std": v.std()})
    h = pd.DataFrame(rows)
    h.to_csv(out / "03_feature_health.csv", index=False)
    dead = h.groupby("feature")["mode_share"].max()
    print(f"features with one value in >=95% of rows in some parliament: {(dead >= .95).sum()}")
    return h


def source_effect_size(df: pd.DataFrame, family: dict, out: Path) -> pd.DataFrame:
    """eta^2 of the parliament on each feature: high = feature mostly encodes the source
    (language / transcription convention), so it is risky for cross-parliament comparisons."""
    rows = []
    for col, fam in family.items():
        v = df[col].astype(float)
        tot = ((v - v.mean()) ** 2).sum()
        between = df.groupby("source")[col].apply(lambda g: len(g) * (g.mean() - v.mean()) ** 2).sum()
        rows.append({"feature": col, "family": fam, "eta2_source": between / tot if tot else np.nan})
    e = pd.DataFrame(rows).sort_values("eta2_source", ascending=False)
    e.to_csv(out / "04_source_effect_size.csv", index=False)
    print(e.groupby("family")["eta2_source"].median().round(3).rename("median eta2 by family"))
    return e


# --------------------------------------------------------------------------- dimension reduction
def pca_by_family(df: pd.DataFrame, family: dict, out: Path) -> None:
    """Cumulative explained variance of a PCA fitted on each feature family."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for fam in sorted(set(family.values())):
        cols = [c for c, f in family.items() if f == fam]
        X = StandardScaler().fit_transform(df[cols].fillna(0))
        p = PCA(n_components=min(20, len(cols))).fit(X)
        ax.plot(range(1, p.n_components_ + 1), np.cumsum(p.explained_variance_ratio_),
                marker=".", label=f"{fam} ({len(cols)} cols)")
    ax.set(title="PCA per family: cumulative explained variance", xlabel="components")
    ax.legend(); plt.tight_layout(); plt.savefig(out / "05_pca_family_variance.png", dpi=120); plt.close()


def pca_scatter(df: pd.DataFrame, cols: list[str], name: str, out: Path, n: int = 20000) -> None:
    """2D PCA of the given columns, colored by parliament and by year; prints top loadings."""
    sub = df[df["n_words"] >= 20].sample(min(n, (df["n_words"] >= 20).sum()), random_state=0)
    X = StandardScaler().fit_transform(sub[cols].fillna(0))
    p = PCA(n_components=2).fit(X)
    Z = p.transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for s in sub["source"].unique():
        m = (sub["source"] == s).to_numpy()
        axes[0].scatter(Z[m, 0], Z[m, 1], s=3, alpha=.4, color=SOURCE_COLORS.get(s), label=s)
    axes[0].legend(markerscale=4); axes[0].set(title=f"{name}: by parliament")
    sc = axes[1].scatter(Z[:, 0], Z[:, 1], s=3, alpha=.4, c=sub["year"], cmap="viridis")
    plt.colorbar(sc, ax=axes[1]); axes[1].set(title=f"{name}: by year")
    ev = p.explained_variance_ratio_
    for a in axes:
        a.set(xlabel=f"PC1 ({ev[0]:.0%})", ylabel=f"PC2 ({ev[1]:.0%})")
    plt.tight_layout(); plt.savefig(out / f"06_pca_scatter_{name}.png", dpi=120); plt.close()
    load = pd.DataFrame(p.components_.T, index=cols, columns=["PC1", "PC2"])
    for pc in load:
        top = load[pc].abs().sort_values(ascending=False).head(5).index
        print(f"[{name}] {pc} top loadings: {', '.join(top)}")


# --------------------------------------------------------------------------- trends & sensitivity
FILTERS = {
    "all": lambda d: d,
    "no_procedural": lambda d: d[~d["procedural"]],
    ">=20 words": lambda d: d[(d["n_words"] >= 20) & ~d["procedural"]],
    ">=50 words": lambda d: d[(d["n_words"] >= 50) & ~d["procedural"]],
}


def trends_and_sensitivity(df: pd.DataFrame, targets: list[str], out: Path) -> pd.DataFrame:
    """Yearly trend per parliament under each filter; slope = change per decade (OLS on yearly means)."""
    rows = []
    for t in targets:
        fig, axes = plt.subplots(1, len(FILTERS), figsize=(4.2 * len(FILTERS), 3.6), sharey=True)
        for ax, (fname, f) in zip(axes, FILTERS.items()):
            d = f(df)
            yearly = d.groupby(["source", "year"])[t].agg(["mean", "count"]).reset_index()
            for s, g in yearly[yearly["count"] >= 30].groupby("source"):
                ax.plot(g["year"], g["mean"], color=SOURCE_COLORS.get(s), label=s)
                if len(g) >= 5:
                    slope = np.polyfit(g["year"], g["mean"], 1, w=np.sqrt(g["count"]))[0] * 10
                    rows.append({"target": t, "filter": fname, "source": s,
                                 "slope_per_decade": slope, "n": int(g["count"].sum()),
                                 "level_mean": np.average(g["mean"], weights=g["count"])})
            ax.set(title=fname)
        axes[0].set_ylabel(t); axes[0].legend(fontsize=7)
        plt.tight_layout(); plt.savefig(out / f"07_trend_{t}.png", dpi=120); plt.close()
    sens = pd.DataFrame(rows)
    sens.to_csv(out / "08_sensitivity.csv", index=False)
    print(sens.pivot_table(index=["target", "source"], columns="filter",
                           values="slope_per_decade").round(4).to_string())
    return sens


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--dict", required=True)
    ap.add_argument("--y")
    ap.add_argument("--out", default="eda/figures")
    ap.add_argument("--max-rows", type=int, default=300_000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df, family, targets = load_data(a.x, a.dict, a.y, a.max_rows)
    print(f"{len(df):,} rows | sources: {df['source'].value_counts().to_dict()} | targets: {targets}")
    plot_coverage(df, out)
    plot_length(df, out)
    feature_health(df, family, out)
    source_effect_size(df, family, out)
    pca_by_family(df, family, out)
    for fams, name in [(["B", "H"], "emotion_lexicon_BH"), (TRANSLATED_FAMILIES, "translated_all"),
                       (sorted(set(family.values())), "all_features")]:
        pca_scatter(df, [c for c, f in family.items() if f in fams], name, out)
    trends_and_sensitivity(df, targets, out)
    print(f"done -> {out.resolve()}")


if __name__ == "__main__":
    main()
