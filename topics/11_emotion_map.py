# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 11 - graph 1 'which themes carry emotion?' : candidate analyses.

    python topics/11_emotion_map.py

P1 emotional map   : per theme, mean speech-level z (within parliament) of valence and arousal,
                     bubble = share of speeches. Pooled = mean over parliaments (equal weight).
P2 arrows          : same map, first 5 vs last 5 covered years (z relative to the period's own
                     parliament mean, so an arrow = theme moving away from the average speech).
P3 chahut          : Assemblée only, rate of protest stage directions per theme vs baseline, and
                     whether lexical emotion agrees with it (external validation of the lexicon).
P4 lexical check   : UK/US, theme means re-scored without the theme's own dictionary words.
Outputs: data/map_theme.csv, data/map_arrows.csv, data/chahut_theme.csv, data/map_lexcheck.csv,
         figures/11_*.png, data/check_11.txt
"""
from __future__ import annotations

import importlib.util
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import DATA, FIGS, ROOT

spec = importlib.util.spec_from_file_location("themes", ROOT / "10_themes.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

DIMS = {"V": "nrc_V_mean", "A": "ctx_high_arousal_fraction", "I": "nrc_V_mean_abs_neutral",
        "T": "tension_v3",    # T = Lou's final Anger Score V3 (10d_tension_v3.py)
        "T1": "tension_cpca"}  # T1 = her 6-feature V1 (10b_tension.py), kept for comparison
LAB = {"assemblee": "Assemblée", "senat": "Sénat", "uk_commons": "Communes", "us_congress": "Congrès"}
rng = np.random.default_rng(0)


def theme_names(cols):
    dic = T.load_dict()
    return {f"th_{k.split(' ')[0]}": k.split(" ", 1)[1] for k in dic}


def zscore(d, cols, by):
    g = d.groupby(by)[cols]
    return (d[cols] - g.transform("mean")) / g.transform("std")


def theme_means(d, th, zc):
    rows = []
    for src, g in d.groupby("source"):
        for t in th:
            x = g[g[t]]
            if len(x) < 200:
                continue
            r = {"source": src, "theme": t, "n": len(x), "share": len(x) / len(g)}
            for k in zc:
                r[k] = x[k].mean()
                r[k + "_se"] = x[k].std() / np.sqrt(len(x))
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    d = pd.read_csv(DATA / "corpus_themes.csv", parse_dates=["date"])
    d = d.merge(pd.read_csv(DATA / "tension.csv", usecols=["id", "tension_cpca", "tension_v3"]), on="id", how="left")
    th = [c for c in d if c.startswith("th_")]
    names = theme_names(th)
    d["year"] = d["date"].dt.year
    zc = [f"z{k}" for k in DIMS]
    d[zc] = zscore(d, list(DIMS.values()), "source").to_numpy()
    lines = []

    # ---- P1 map
    m = theme_means(d, th, zc)
    m["name"] = m["theme"].map(names)
    m.to_csv(DATA / "map_theme.csv", index=False)
    pooled = m.groupby("name")[zc + ["share"]].mean()
    cons = m.groupby("name")["zV"].agg(lambda s: f"{(s < 0).sum()}/{len(s)}")
    pooled["V<0 in"] = cons
    lines += ["P1 theme means (z within parliament), pooled over parliaments:",
              pooled.sort_values("zV").round(3).to_string(), "",
              "per parliament zV:", m.pivot(index="name", columns="source", values="zV").round(2).to_string(), "",
              "per parliament zA:", m.pivot(index="name", columns="source", values="zA").round(2).to_string(), ""]
    # rank agreement across parliaments (is the map universal?)
    pv = m.pivot(index="name", columns="source", values="zV")
    rho = pv.corr(method="spearman")
    lines += ["Spearman between parliaments on theme valence ranking:", rho.round(2).to_string(), ""]

    # ---- P2 arrows
    rows = []
    for src, g in d.groupby("source"):
        ys = sorted(g["year"].unique())
        for lab, yrs in (("early", ys[:5]), ("late", ys[-5:])):
            gg = g[g["year"].isin(yrs)].copy()
            gg[zc] = zscore(gg, list(DIMS.values()), "source").to_numpy()
            tm = theme_means(gg, th, zc)
            tm["period"] = lab
            tm["years"] = f"{yrs[0]}-{yrs[-1]}"
            rows.append(tm)
    ar = pd.concat(rows)
    ar["name"] = ar["theme"].map(names)
    ar.to_csv(DATA / "map_arrows.csv", index=False)
    w = ar.pivot_table(index=["source", "name"], columns="period", values=["zV", "zA", "share"])
    dv = (w[("zV", "late")] - w[("zV", "early")]).unstack(0)
    da = (w[("zA", "late")] - w[("zA", "early")]).unstack(0)
    lines += ["P2 change late - early in zV (relative to the period's average speech):", dv.round(2).to_string(), "",
              "P2 change in zA:", da.round(2).to_string(), "",
              "share of themes moving to more negative valence per parliament: " +
              (dv < 0).sum().astype(str).str.cat(dv.notna().sum().astype(str), sep="/").to_string(), ""]

    # ---- P3 chahut (AN)
    an = d[d.source == "assemblee"]
    base = an["chahut"].mean()
    ch = []
    for t in th:
        x = an[an[t]]
        p = x["chahut"].mean()
        se = np.sqrt(p * (1 - p) / len(x))
        ch.append({"theme": t, "name": names[t], "n": len(x), "chahut": p, "lo": p - 1.96 * se, "hi": p + 1.96 * se,
                   "ratio": p / base, "applause": x["applause"].mean(),
                   "zV": x["zV"].mean(), "zA": x["zA"].mean(), "zI": x["zI"].mean(), "zT": x["zT"].mean()})
    ch = pd.DataFrame(ch).sort_values("ratio")
    ch.to_csv(DATA / "chahut_theme.csv", index=False)
    rV, pV = spearmanr(ch["ratio"], ch["zV"])
    rA, pA = spearmanr(ch["ratio"], ch["zA"])
    rT, pT = spearmanr(ch["ratio"], ch["zT"])
    qt = pd.qcut(an["zT"].rank(method="first"), 5, labels=False)
    by_qt = an.groupby(qt)["chahut"].mean()
    # speech-level: is chahut more likely in lexically negative / aroused speeches?
    q = pd.qcut(an["zV"], 5, labels=False)
    by_q = an.groupby(q)["chahut"].mean()
    qa = pd.qcut(an["zA"].rank(method="first"), 5, labels=False)
    by_qa = an.groupby(qa)["chahut"].mean()
    lines += [f"P3 chahut base rate AN = {base:.4f} ({an['chahut'].sum():,} speeches)",
              ch[["name", "n", "chahut", "ratio", "applause", "zV", "zA"]].round(4).to_string(index=False),
              f"theme-level Spearman chahut ratio vs zV: {rV:+.2f} (p={pV:.3f}); vs zA: {rA:+.2f} (p={pA:.3f}); "
              f"vs Lou tension zT: {rT:+.2f} (p={pT:.3f})",
              "speech-level chahut rate by Lou tension quintile (1=calmest): " + " ".join(f"{v:.4f}" for v in by_qt),
              "speech-level chahut rate by valence quintile (1=most negative): " + " ".join(f"{v:.4f}" for v in by_q),
              "speech-level chahut rate by arousal quintile (1=calmest): " + " ".join(f"{v:.4f}" for v in by_qa), ""]

    # ---- P4 lexical check (UK/US, English lexicon)
    import nrc  # opinion/nrc.py, on sys.path via common
    dic = T.load_dict()
    txt = pd.read_csv(DATA / "corpus.csv", usecols=["id", "clean_text"]).set_index("id")["clean_text"]
    lx = []
    for src in ("uk_commons", "us_congress"):
        g = d[d.source == src]
        ref = g.sample(min(8000, len(g)), random_state=0)
        sref = nrc.score_frame(txt.loc[ref["id"]])
        mu, sd = sref["V"].mean(), sref["V"].std()
        for t in th:
            x = g[g[t]]
            if len(x) < 200:
                continue
            x = x.sample(min(2500, len(x)), random_state=0)
            code = [k for k in dic if k.startswith(t[3:])][0]
            words = {w.lower() for term, _ in dic[code]["en"] for w in re.findall(r"[A-Za-z]+", term)}
            words = re.compile("(?:" + "|".join(sorted(map(re.escape, words))) + r")(?:s|es)?", re.I)
            texts = txt.loc[x["id"]]
            full = nrc.score_frame(texts)["V"]
            excl = nrc.score_frame(texts, exclude=words)["V"]
            lx.append({"source": src, "name": names[t], "zV_full": (full.mean() - mu) / sd,
                       "zV_excl": (excl.mean() - mu) / sd, "n": len(x)})
        print("lexcheck done", src, flush=True)
    lx = pd.DataFrame(lx)
    lx.to_csv(DATA / "map_lexcheck.csv", index=False)
    for src, g in lx.groupby("source"):
        r, _ = spearmanr(g["zV_full"], g["zV_excl"])
        lines.append(f"P4 {src}: Spearman theme ranking full vs without theme words = {r:+.2f}")
    lines += [lx.round(3).to_string(index=False), ""]

    # ---- figures
    colors = plt.cm.tab10(np.arange(10))
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (nm, r) in enumerate(pooled.iterrows()):
        ax.scatter(r["zV"], r["zA"], s=4000 * r["share"] + 30, color=colors[i % 10], alpha=.55, edgecolor="k")
        ax.annotate(nm, (r["zV"], r["zA"]), fontsize=8, ha="center", va="center")
    ax.axhline(0, c="grey", lw=.6); ax.axvline(0, c="grey", lw=.6)
    ax.set_xlabel("valence (écart-type vs discours moyen du parlement)  ← négatif | positif →")
    ax.set_ylabel("arousal  ← calme | agité →")
    ax.set_title("Carte émotionnelle des thèmes (moyenne des 4 parlements)")
    ax.text(.02, .97, "zone « colère »", transform=ax.transAxes, fontsize=9, color="firebrick", va="top")
    fig.tight_layout(); fig.savefig(FIGS / "11_map.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(ch["name"], ch["ratio"], xerr=[(ch["chahut"] - ch["lo"]) / base, (ch["hi"] - ch["chahut"]) / base],
            color=["firebrick" if v > 1 else "grey" for v in ch["ratio"]])
    ax.axvline(1, c="k", lw=.8)
    ax.set_xlabel("taux de chahut (exclamations, protestations) / taux moyen")
    ax.set_title("Assemblée : quels thèmes font réagir l'hémicycle ?")
    fig.tight_layout(); fig.savefig(FIGS / "11_chahut.png", dpi=130); plt.close(fig)

    (DATA / "check_11.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
