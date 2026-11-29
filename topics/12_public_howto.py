# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 12 - graph 3 'press / citizens / parliament: HOW do they talk?' (exploratory, not pre-registered).

    python topics/12_public_howto.py

Q1 mirror   : does parliament rank topics by negativity like the press does? Topic means of press tone
              (GDELT) vs parliamentary valence (speech z within parliament), same months (2017+).
Q2 peaks    : within each parliament x topic, months in the top decile of press (or citizen) attention
              vs other months: difference in intensity, valence, share. Placebo = circular shifts of the
              public series (keeps its autocorrelation, breaks the timing), 500 draws.
Q3 signed   : panel model of step 7 with SIGNED outcomes: press tone(t-1) -> parliamentary valence(t),
              citizens(t-1) -> valence(t); topic-permutation placebo.
Q4 chahut   : Assemblée, protest stage directions in press-peak months vs other months.
Outputs: data/public_*.csv, figures/12_*.png, data/check_12.txt
"""
from __future__ import annotations

import importlib.util

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import COUNTRY, DATA, EXTERNAL, FIGS, LANG, PRECISION_FAIL, ROOT, TOPICS

spec = importlib.util.spec_from_file_location("pm", ROOT / "07_panel_models.py")
PM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PM)
rng = np.random.default_rng(1)
N_PERM = 500


def mirror(lines):
    d = pd.read_csv(DATA / "corpus_topics.csv", parse_dates=["date"],
                    usecols=["date", "source", "nrc_V_mean", *TOPICS])
    d["zV"] = d.groupby("source")["nrc_V_mean"].transform(lambda s: (s - s.mean()) / s.std())
    d = d[d.date >= "2017-01-01"]
    g = pd.read_csv(EXTERNAL / "gdelt_monthly.csv", parse_dates=["month"])
    g = g[g.month >= "2017-01-01"]
    rows = []
    for src, x in d.groupby("source"):
        last = x["date"].max()
        tone = g[(g.country == COUNTRY[src]) & (g.month <= last)].groupby("topic")["tone"].mean()
        for t in TOPICS:
            if (LANG[src], t) in PRECISION_FAIL or x[t].sum() < 100 or t not in tone or pd.isna(tone[t]):
                continue
            rows.append({"source": src, "topic": t, "parl_zV": x.loc[x[t], "zV"].mean(), "n": int(x[t].sum()),
                         "press_tone": tone[t]})
    m = pd.DataFrame(rows)
    m["press_z"] = m.groupby("source")["press_tone"].transform(lambda s: (s - s.mean()) / s.std())
    m["parl_z"] = m.groupby("source")["parl_zV"].transform(lambda s: (s - s.mean()) / s.std())
    m["gap"] = m["parl_z"] - m["press_z"]  # > 0: parliament relatively less negative than press
    m.to_csv(DATA / "public_mirror.csv", index=False)
    lines.append("Q1 mirror (topic means, 2017+; z across topics within parliament):")
    lines.append(m.round(3).to_string(index=False))
    for src, x in m.groupby("source"):
        r, p = spearmanr(x["press_tone"], x["parl_zV"]) if len(x) >= 4 else (np.nan, np.nan)
        lines.append(f"  {src}: {len(x)} topics, Spearman press tone vs parl valence = {r:+.2f} (p={p:.2f})")
    r, p = spearmanr(m["press_z"], m["parl_z"])
    lines += [f"  pooled (z within parliament): Spearman = {r:+.2f} (p={p:.3f}, n={len(m)})", ""]
    return m


def peak_diff(p, pub, ys, q=0.9, shift=None):
    out = {y: [] for y in ys}
    for _, g in p.groupby(["source", "topic"]):
        g = g.dropna(subset=[pub])
        if len(g) < 24:
            continue
        s = g[pub].to_numpy()
        if shift is not None:
            s = np.roll(s, int(rng.integers(12, len(s) - 12)))
        hi = s >= np.quantile(s, q)
        for y in ys:
            v = g[y].to_numpy()
            ok = ~np.isnan(v)
            if (hi & ok).sum() >= 2 and (~hi & ok).sum() >= 5:
                out[y].append(v[hi & ok].mean() - v[~hi & ok].mean())
    return {y: (np.mean(v) if v else np.nan, len(v)) for y, v in out.items()}


def peaks(p, lines):
    ys = ["emo_intensity_z", "emo_valence_z", "share_z"]
    rows = []
    for pub in ["press_att", "trends"]:
        obs = peak_diff(p, pub, ys)
        null = [peak_diff(p, pub, ys, shift=True) for _ in range(N_PERM)]
        for y in ys:
            nv = np.array([n[y][0] for n in null])
            nv = nv[~np.isnan(nv)]
            rows.append({"public": pub, "parl_var": y, "diff_sd": obs[y][0], "n_pairs": obs[y][1],
                         "p_shift": float(np.mean(np.abs(nv) >= abs(obs[y][0]))),
                         "null_lo": np.quantile(nv, .025), "null_hi": np.quantile(nv, .975)})
    r = pd.DataFrame(rows)
    r.to_csv(DATA / "public_peaks.csv", index=False)
    lines += ["Q2 top-decile attention months minus other months (SD units, mean over pairs):",
              r.round(3).to_string(index=False), ""]
    return r


def signed(p, lines):
    p = p.copy()
    p = PM.add_lags(p, ["press_tone_z", "trends_z", "press_att_z", "emo_valence_z"], lags=(1,))
    p["pk"] = p["source"] + "|" + p["topic"]
    p["pt"] = p["source"] + "|" + p["month"].astype(str)
    rows = []
    for x in ["press_tone_z", "trends_z", "press_att_z"]:
        r = PM.fit(p, "emo_valence_z", f"{x}_l1", "emo_valence_z_l1")
        if r is None:
            continue
        null = []
        for _ in range(200):
            dd = p.assign(**{f"{x}_l1": PM.permuted(p, f"{x}_l1")}).dropna(
                subset=["emo_valence_z", f"{x}_l1", "emo_valence_z_l1"])
            null.append(PM.beta_only(dd, "emo_valence_z", f"{x}_l1", "emo_valence_z_l1"))
        r["p_placebo"] = float(np.mean(np.abs(null) >= abs(r["b"])))
        rows.append({"public": x, "parl_var": "emo_valence_z", **r})
        print("signed", x, r, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(DATA / "public_signed.csv", index=False)
    lines += ["Q3 public(t-1) -> parliamentary VALENCE(t), two-way FE + lagged DV:", res.round(4).to_string(index=False), ""]
    return res


def chahut_peaks(p, lines):
    th = pd.read_csv(DATA / "corpus_themes.csv", usecols=["id", "chahut"])
    d = pd.read_csv(DATA / "corpus_topics.csv", parse_dates=["date"], usecols=["id", "date", "source", *TOPICS])
    d = d[d.source == "assemblee"].merge(th, on="id")
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    rows = []
    for t in TOPICS:
        if ("fr", t) in PRECISION_FAIL:
            continue
        x = d[d[t]].groupby("month").agg(ch=("chahut", "mean"), n=("chahut", "size")).reset_index()
        pp = p[(p.source == "assemblee") & (p.topic == t)][["month", "press_att"]]
        x = x.merge(pp, on="month").dropna()
        x = x[x.n >= 20]
        if len(x) < 24:
            continue
        hi = x["press_att"] >= x["press_att"].quantile(.9)
        rows.append({"topic": t, "months": len(x), "chahut_peak": x.loc[hi, "ch"].mean(),
                     "chahut_other": x.loc[~hi, "ch"].mean()})
    r = pd.DataFrame(rows)
    lines += ["Q4 Assemblée chahut rate, press-peak months vs others:", r.round(4).to_string(index=False), ""]
    return r


def main() -> None:
    lines = []
    m = mirror(lines)
    p = pd.read_csv(DATA / "panel.csv", parse_dates=["month"])
    p = p[p.pair_ok & (p.topic != "ai_strict")]
    pk = peaks(p, lines)
    sg = signed(p, lines)
    chahut_peaks(p, lines)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for src, x in m.groupby("source"):
        ax.scatter(x["press_z"], x["parl_z"], label=src, s=60)
        for _, r in x.iterrows():
            ax.annotate(r["topic"], (r["press_z"], r["parl_z"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    lim = [-2.2, 2.2]
    ax.plot(lim, lim, c="grey", lw=.7, ls="--")
    ax.set_xlabel("ton de la presse (z entre sujets)  ← négatif | positif →")
    ax.set_ylabel("valence parlementaire (z entre sujets)")
    ax.set_title("Le parlement classe-t-il les sujets comme la presse ?")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIGS / "12_mirror.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    lab = {"emo_intensity_z": "intensité", "emo_valence_z": "valence", "share_z": "part du sujet"}
    for i, pub in enumerate(["press_att", "trends"]):
        x = pk[pk.public == pub]
        yy = np.arange(len(x)) + i * 0.3
        ax.errorbar(x["diff_sd"], yy, fmt="o", label={"press_att": "pic presse", "trends": "pic citoyens"}[pub])
        ax.hlines(yy, x["null_lo"], x["null_hi"], color="lightgrey", lw=6, zorder=0)
    ax.set_yticks(np.arange(3) + .15, [lab[v] for v in pk.parl_var.unique()])
    ax.axvline(0, c="k", lw=.7); ax.set_xlabel("écart pendant les 10 % de mois les plus suivis (écarts-types)")
    ax.legend(fontsize=8); ax.set_title("Pendant les pics d'attention, le parlement change-t-il ? (gris = placebo)")
    fig.tight_layout(); fig.savefig(FIGS / "12_peaks.png", dpi=130); plt.close(fig)

    (DATA / "check_12.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
