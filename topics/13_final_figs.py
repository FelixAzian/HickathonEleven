# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 13 - candidate final figures for graphs 1 and 3.

    python topics/13_final_figs.py

Graph 1: slope chart, Assemblée themes ranked by lexical tension (Lou's score, words) vs by chahut
         (protest stage directions, behaviour).
Graph 3: during the 10 % most-covered months, what changes in parliament: volume vs tone.
Outputs: figures/13_graph1_slope.png, figures/13_graph3_peaks.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import DATA, FIGS

ACC, GREY = "#c2412d", "#9aa3b2"
THEME_EN = {"Économie & emploi": "Economy & jobs", "Finances publiques": "Public finances",
            "Retraites & social": "Pensions & welfare", "Immigration & asile": "Immigration & asylum",
            "Europe & souveraineté": "Europe & sovereignty", "Climat & énergie": "Climate & energy",
            "Santé & crise sanitaire": "Health & pandemic", "Institutions & démocratie": "Institutions & democracy",
            "International & défense": "Foreign affairs & defence", "Numérique, IA & info": "Digital, AI & media"}


def graph1() -> None:
    c = pd.read_csv(DATA / "chahut_theme.csv")
    c["r_t"] = c["zT"].rank(ascending=False)
    c["r_c"] = c["ratio"].rank(ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    for _, r in c.iterrows():
        jump = r["r_t"] - r["r_c"]
        col = ACC if jump >= 4 else ("#3567b0" if jump <= -4 else GREY)
        lw = 2.6 if abs(jump) >= 4 else 1.4
        ax.plot([0, 1], [r["r_t"], r["r_c"]], color=col, lw=lw, marker="o")
        ax.text(-0.04, r["r_t"], r["name"], ha="right", va="center", fontsize=9, color=col if col != GREY else "k")
        ax.text(1.04, r["r_c"], f"{r['name']}  ×{r['ratio']:.2f}".replace(".", ","), ha="left", va="center",
                fontsize=9, color=col if col != GREY else "k")
    ax.set_xlim(-0.9, 1.9); ax.set_ylim(10.6, 0.4); ax.axis("off")
    ax.text(0, 0, "Classement par le VOCABULAIRE\n(score de tension, lexique)", ha="center", va="bottom",
            fontsize=10, fontweight="bold")
    ax.text(1, 0, "Classement par le CHAHUT\n(exclamations, protestations)", ha="center", va="bottom",
            fontsize=10, fontweight="bold")
    fig.suptitle("Assemblée nationale : les sujets qui font réagir l'hémicycle\nne sont pas ceux au vocabulaire le plus tendu",
                 fontsize=12, y=0.99)
    fig.text(0.5, 0.01, "Rang 1 = le plus tendu. ×1,56 = taux de chahut / taux moyen. 1 910 discours chahutés sur 135 000.",
             ha="center", fontsize=8, color="#5d6676")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93)); fig.savefig(FIGS / "13_graph1_slope.png", dpi=150); plt.close(fig)


def graph3() -> None:
    p = pd.read_csv(DATA / "public_peaks.csv")
    lab = {"share_z": "Topic share\n(talking MORE about it)", "emo_intensity_z": "Emotional intensity",
           "emo_valence_z": "Valence\n(negative ← → positive)"}
    order = ["share_z", "emo_intensity_z", "emo_valence_z"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (pub, title) in zip(axes, [("press_att", "PRESS attention peaks (GDELT)"),
                                       ("trends", "CITIZEN attention peaks (Google Trends)")]):
        x = p[p.public == pub].set_index("parl_var").loc[order]
        y = range(len(order))[::-1]
        ax.barh(list(y), [1] * 3, left=-0.5, color="none")
        for yy, (_, r) in zip(y, x.iterrows()):
            ax.plot([r["null_lo"], r["null_hi"]], [yy, yy], color="#e3e6ec", lw=12, solid_capstyle="butt", zorder=0)
            sig = r["p_shift"] < 0.05
            ax.plot(r["diff_sd"], yy, "o", ms=10, color=ACC if sig else GREY, zorder=2)
            ax.text(r["diff_sd"] + (0.06 if r["diff_sd"] >= 0 else -0.06), yy + 0.22,
                    f"{r['diff_sd']:+.2f} SD", ha="center", fontsize=9,
                    color=ACC if sig else "#5d6676")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(list(y), [lab[o] for o in order], fontsize=9)
        ax.set_xlim(-0.6, 1.15); ax.set_title(title, fontsize=10)
        ax.set_xlabel("top-10% attention months minus others (SD)", fontsize=8)
    fig.suptitle("When the public gets worked up, parliament talks MORE about the topic, not more emotionally", fontsize=12)
    fig.text(0.5, 0.005, "Grey band = 95% of 500 placebos (public series shifted in time). Red = outside the placebo band. 13 parliament x topic pairs.",
             ha="center", fontsize=8, color="#5d6676")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93)); fig.savefig(FIGS / "13_graph3_peaks.png", dpi=150); plt.close(fig)


def graph1_dots() -> None:
    """Graph 1 (team choice): tension fingerprint of each theme, one dot per parliament."""
    import numpy as np
    m = pd.read_csv(DATA / "map_theme.csv")
    col = {"assemblee": "#2b5ba8", "senat": "#a23b4a", "uk_commons": "#2e7d5b", "us_congress": "#c27c1e"}
    lab = {"assemblee": "French Assemblée nationale", "senat": "French Sénat", "uk_commons": "UK House of Commons",
           "us_congress": "US Congress"}
    mk = {"assemblee": "o", "senat": "^", "uk_commons": "s", "us_congress": "D"}
    m["name"] = m["name"].map(THEME_EN).fillna(m["name"])
    order = m.groupby("name")["zT"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    for i, name in enumerate(order.index):
        ax.axhspan(i - .5, i + .5, color="#f4f5f7" if i % 2 else "white", zorder=0)
        g = m[m.name == name]
        ax.plot([g.zT.min(), g.zT.max()], [i, i], color="#c9ced8", lw=3, zorder=1, solid_capstyle="round")
        for k, (src, r) in enumerate(g.set_index("source").iterrows()):
            ax.errorbar(r["zT"], i + (list(col).index(src) - 1.5) * 0.09, xerr=1.96 * r["zT_se"], fmt=mk[src],
                        color=col[src], ms=7, capsize=0, elinewidth=1, zorder=3,
                        label=lab[src] if i == 0 else None)
        ax.text(order[name], i + .32, f"{order[name]:+.2f}", ha="center", fontsize=7.5, color="#5d6676")
    ax.axvline(0, color="k", lw=.8)
    ax.text(0.005, len(order) - .45, "average speech of\nthe same parliament", fontsize=7, color="#5d6676",
            va="top")
    ax.set_yticks(range(len(order)), order.index, fontsize=10)
    ax.set_ylim(-.6, len(order) - .4)
    ax.set_xlabel("political tension of speeches on the topic, relative to the average speech of the same "
                  "parliament (SD)\n← calmer        more tense →", fontsize=9)
    tm = m.groupby("name")["zT"].transform("mean")
    pm = m.groupby("source")["zT"].transform("mean")
    tot = ((m.zT - m.zT.mean()) ** 2).sum()
    sh_t, sh_p = ((tm - m.zT.mean()) ** 2).sum() / tot, ((pm - m.zT.mean()) ** 2).sum() / tot
    ax.set_title("The emotional fingerprint of topics: the topic matters more than the country\n"
                 f"{sh_t:.0%} of the differences come from the topic, {sh_p:.0%} from the parliament", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    fig.text(0.01, 0.005, "Tension = team score (constrained PCA on valence, arousal, intense negativity, "
             "confrontation, cooperation; Lou's model). Part of the gap comes\nfrom each topic's own vocabulary. "
             "717,365 speeches; topics = team dictionary (≥ 2 hits). Bars = 95% CI.", fontsize=7, color="#5d6676")
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIGS / "13_graph1_dots.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    graph1_dots()
    graph1_pitch3()
    graph3()


def graph1_pitch() -> None:
    """Graph 1, pitch version: one dot per topic (mean of the 4 parliaments), 2 outliers highlighted."""
    m = pd.read_csv(DATA / "map_theme.csv")
    m["name"] = m["name"].map(THEME_EN).fillna(m["name"])
    s = m.groupby("name")["zT"].mean().sort_values()
    tm = m.groupby("name")["zT"].transform("mean")
    share = ((tm - m.zT.mean()) ** 2).sum() / ((m.zT - m.zT.mean()) ** 2).sum()
    top = set(s.index[-2:])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (name, v) in enumerate(s.items()):
        c = ACC if name in top else GREY
        ax.plot([0, v], [i, i], color=c, lw=3 if name in top else 2, solid_capstyle="round")
        ax.plot(v, i, "o", ms=13 if name in top else 8, color=c)
        ax.text(min(-0.05, v - 0.05), i, name, ha="right", va="center", fontsize=12 if name in top else 10.5,
                fontweight="bold" if name in top else "normal", color="#1b2230" if name in top else "#5d6676")
    ax.axvline(0, color="#1b2230", lw=1)
    ax.set_xlim(-0.75, 0.85); ax.set_ylim(-0.7, len(s) - 0.3); ax.axis("off")
    ax.annotate("", xy=(0.48, len(s) - 3.75), xytext=(0.30, len(s) - 3.75),
                arrowprops=dict(arrowstyle="->", color="#5d6676"))
    ax.text(0.30, len(s) - 3.25, "more tense than the average speech\nof the same parliament", fontsize=9,
            color="#5d6676", ha="left", va="center")
    fig.text(0.04, 0.93, "Two topics raise the tension in every parliament", fontsize=16, fontweight="bold",
             color="#1b2230")
    fig.text(0.04, 0.875, f"{share:.0%} of the differences in tension come from the topic, not the country "
             "(France, UK, US)", fontsize=11, color="#5d6676")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.04)
    fig.savefig(FIGS / "13_graph1_pitch.png", dpi=170); plt.close(fig)


def graph1_pitch3() -> None:
    """Graph 1, pitch version with countries: France (AN+Sénat mean), UK, US; 2 outliers highlighted."""
    m = pd.read_csv(DATA / "map_theme.csv")
    m["name"] = m["name"].map(THEME_EN).fillna(m["name"])
    m["country"] = m["source"].map({"assemblee": "France", "senat": "France", "uk_commons": "UK",
                                    "us_congress": "US"})
    c = m.groupby(["name", "country"])["zT"].mean().unstack()
    s = m.groupby("name")["zT"].mean().sort_values()
    tm = m.groupby("name")["zT"].transform("mean")
    share = ((tm - m.zT.mean()) ** 2).sum() / ((m.zT - m.zT.mean()) ** 2).sum()
    top = set(s.index[-2:])
    col = {"France": "#2b5ba8", "UK": "#2e7d5b", "US": "#c27c1e"}
    mk = {"France": "o", "UK": "s", "US": "D"}
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for i, name in enumerate(s.index):
        hl = name in top
        row = c.loc[name]
        ax.plot([row.min(), row.max()], [i, i], color="#c9ced8" if not hl else "#e7b3a9", lw=6 if hl else 4,
                solid_capstyle="round", zorder=1)
        for k in ["France", "UK", "US"]:
            ax.plot(row[k], i, mk[k], ms=11 if hl else 8, color=col[k], zorder=3,
                    markeredgecolor="white", markeredgewidth=1)
        ax.text(-0.19, i, name, ha="right", va="center", fontsize=12 if hl else 10.5,
                fontweight="bold" if hl else "normal", color="#1b2230" if hl else "#5d6676")
    ax.plot([0, 0], [-0.5, len(s) - 0.45], color="#1b2230", lw=1, ls=(0, (4, 3)))
    ax.text(0.01, len(s) - 0.45, "average", fontsize=9, color="#1b2230", ha="left", va="bottom")
    ax.text(0, -1.05, "← calmer        more tense than the average speech of the same parliament →",
            fontsize=8.5, color="#5d6676", ha="center", va="top")
    ax.set_xlim(-0.75, 1.05); ax.set_ylim(-1.5, len(s) - 0.1); ax.axis("off")
    fig.text(0.04, 0.93, "Two topics raise the tension in every parliament", fontsize=16, fontweight="bold",
             color="#1b2230")
    fig.text(0.04, 0.875, f"{share:.0%} of the differences in tension come from the topic, not the country",
             fontsize=11, color="#5d6676")
    for x0, k in zip([0.04, 0.15, 0.225], ["France", "UK", "US"]):
        fig.text(x0, 0.82, ("●" if k == "France" else "■" if k == "UK" else "◆") + " " + k, fontsize=11,
                 color=col[k], fontweight="bold")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.79, bottom=0.03)
    fig.savefig(FIGS / "13_graph1_pitch.png", dpi=170); plt.close(fig)


def graph3_emotion() -> None:
    """Graph 3 candidate: press negativity vs parliamentary tension, levels (topics) vs dynamics (months)."""
    import numpy as np
    from scipy.stats import pearsonr
    lv = pd.read_csv(DATA / "press_parl_levels.csv")
    dy = pd.read_csv(DATA / "press_parl_emotion.csv")
    en = {"immigration": "Immigration", "climat": "Climate", "europe": "Europe", "sante": "Health",
          "economie": "Economy"}
    col = {"assemblee": "#2b5ba8", "senat": "#2b5ba8", "uk_commons": "#2e7d5b", "us_congress": "#c27c1e"}
    mk = {"assemblee": "o", "senat": "o", "uk_commons": "s", "us_congress": "D"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for _, r in lv.iterrows():
        a.plot(r["press_neg"], r["parl_tension"], mk[r["source"]], ms=9, color=col[r["source"]],
               markeredgecolor="white")
    # one label per topic, next to its cluster (France points), manual offsets to avoid overlaps
    off = {"immigration": (-0.05, -0.06, "right"), "climat": (0.0, -0.11, "center"), "europe": (-0.04, 0.05, "right"),
           "sante": (0.05, -0.02, "left"), "economie": (0.05, -0.07, "left")}
    for t, g in lv.groupby("topic"):
        fr = g[g.source == "assemblee"].iloc[0]
        dx, dy_, ha = off[t]
        a.text(fr["press_neg"] + dx, fr["parl_tension"] + dy_, en[t], ha=ha, fontsize=9, color="#1b2230",
               fontweight="bold")
    a.set_ylim(-0.3, 1.2)
    k, c0 = np.polyfit(lv["press_neg"], lv["parl_tension"], 1)
    xs = np.linspace(lv["press_neg"].min(), lv["press_neg"].max(), 10)
    a.plot(xs, k * xs + c0, color="#9aa3b2", lw=1.5, ls="--", zorder=0)
    r, p = pearsonr(lv["press_neg"], lv["parl_tension"])
    a.set_xlabel("how negatively the PRESS covers the topic (GDELT tone, sign flipped)", fontsize=9)
    a.set_ylabel("tension of PARLIAMENT speeches on the topic\n(vs average speech of the same parliament, SD)",
                 fontsize=9)
    a.set_title(f"Across topics: same emotional hierarchy (r = {r:.2f})", fontsize=11)
    a.spines[["top", "right"]].set_visible(False)
    for i, (lab, c, m_) in enumerate([("France", "#2b5ba8", "o"), ("UK", "#2e7d5b", "s"), ("US", "#c27c1e", "D")]):
        a.plot([], [], m_, color=c, label=lab, ms=8)
    a.legend(loc="upper left", fontsize=8, frameon=False)
    x = dy[dy.parl_var == "tension"].set_index("timing").loc[["same month", "next month"]]
    ys = [1, 0]
    for yy, (t, rr) in zip(ys, x.iterrows()):
        b.errorbar(rr["b"], yy, xerr=1.96 * rr["se"], fmt="o", ms=9, color="#9aa3b2", capsize=4, lw=2)
        b.text(rr["b"], yy + 0.18, f"{rr['b']:+.2f} SD (p = {rr['p']:.2f})", ha="center", fontsize=9,
               color="#5d6676")
    b.axvline(0, color="#1b2230", lw=1, ls=(0, (4, 3)))
    b.set_yticks(ys, ["same month", "next month"], fontsize=10)
    b.set_ylim(-0.6, 1.6); b.set_xlim(-0.6, 0.6)
    b.set_xlabel("change in parliament tension when the press\nturns 1 SD more negative on the topic", fontsize=9)
    b.set_title("Month to month: parliament does not follow", fontsize=11)
    b.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Parliaments share the press's view of which topics are sensitive, but not its mood swings",
                 fontsize=13, fontweight="bold", x=0.02, ha="left")
    fig.text(0.02, 0.01, "France, UK, US, 2017-2024 (UK to 2019). Left: one point per topic x parliament. Right: "
             "two-way fixed effects (parliament x topic, parliament x month), 95% CI, topic-permutation placebo "
             "p > 0.9.\nBoth measures are lexical: part of the shared hierarchy comes from shared topic vocabulary.",
             fontsize=7.5, color="#5d6676")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93)); fig.savefig(FIGS / "15_graph3_emotion.png", dpi=150); plt.close(fig)


def graph3_pitch() -> None:
    """Graph 3, pitch version: attention after a news peak, three actors, no bands."""
    mc = pd.read_csv(DATA / "memory_curves.csv")
    ev = pd.read_csv(DATA / "memory_events.csv")
    hl = ev[ev.reacted].groupby("actor")["half_life"].mean()
    col = {"Press": "#3567b0", "Citizens": "#c27c1e", "Parliament": "#c2412d"}
    lab = {"Press": "Press", "Citizens": "Citizens", "Parliament": "Parliament"}
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    for a in ["Press", "Citizens", "Parliament"]:
        x = mc[mc.actor == a].sort_values("rel")
        x = x[x.rel <= 9]
        ax.plot(x.rel, x["mean"], color=col[a], lw=4 if a == "Parliament" else 2.6,
                alpha=1 if a == "Parliament" else .85, solid_capstyle="round")
    # direct labels on the falling part of each curve
    for k, a in enumerate(["Press", "Citizens", "Parliament"]):
        ax.text(3.7, 0.95 - 0.13 * k, f"{lab[a]}  ·  half-life ≈ {hl[a]:.0f} months", color=col[a], fontsize=11,
                fontweight="bold" if a == "Parliament" else "normal", va="center")
    ax.plot([0, 0], [-0.32, 1.02], color="#1b2230", lw=1, ls=(0, (4, 3)))
    ax.text(0.15, 1.0, "news peak", fontsize=9, color="#1b2230", va="center")
    ax.axhline(0, color="#c9ced8", lw=1)
    ax.text(9.1, 0.0, "back to\nnormal", fontsize=9, color="#5d6676", va="center")
    ax.set_xlim(-6, 10.6); ax.set_ylim(-0.35, 1.1)
    ax.set_xticks([-6, -3, 0, 3, 6, 9], ["−6", "−3", "0", "+3", "+6", "+9 months"], fontsize=10, color="#5d6676")
    ax.set_yticks([])
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#c9ced8")
    fig.text(0.04, 0.93, "Parliament forgets a topic as fast as the news cycle", fontsize=16, fontweight="bold",
             color="#1b2230")
    fig.text(0.04, 0.875, "Attention after 17 press peaks (France and US, 2017-2024): attention halves within 2-3 months for all three "
             "", fontsize=10.5, color="#5d6676")
    fig.subplots_adjust(left=0.04, right=0.97, top=0.8, bottom=0.09)
    fig.savefig(FIGS / "16_graph3_pitch.png", dpi=170); plt.close(fig)
