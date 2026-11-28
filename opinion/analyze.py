# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Lead-lag analysis between parliamentary and citizen emotion series (UK pilot).

    python opinion/analyze.py

Inputs : opinion/data/series_{weekly,monthly}.csv, opinion/data/emobank_validation.csv
Outputs: opinion/figures/*.png, opinion/data/results.csv, opinion/data/event_study.csv,
         opinion/data/verdict.txt

Decision rules were fixed BEFORE looking at the results (see the study plan):
  influence      Granger p_holm < .05, same direction weekly AND monthly, placebo n.s.,
                 EmoBank validation r >= .3 for that dimension
  co-reaction    event effects beyond the random-date placebo for both series, no Granger
  inconclusive   otherwise
"""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.ar_model import ar_select_order
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

from common import DATA, END, EVENTS, FIGS, START

warnings.filterwarnings("ignore")
CFG = {"weekly": {"maxlag": 4, "ccf": 8, "shift": 52},
       "monthly": {"maxlag": 3, "ccf": 6, "shift": 12}}
TOPICS, DIMS = ["all", "brexit"], ["V", "A"]
DIM_LABEL = {"V": "valence", "A": "arousal"}
COL = {"parl": "#c0392b", "cit": "#1f4e9c", "trends": "#7f8c8d"}
rng = np.random.default_rng(0)


# --------------------------------------------------------------------------- helpers
def zs(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Drop missing periods (recess weeks -> 'sitting time'), difference if either series
    is non-stationary (ADF p > .05), then standardise."""
    d = df.dropna()
    diffed = any(adfuller(d[c], autolag="AIC")[1] > 0.05 for c in d.columns[:2])
    if diffed:
        d = d.diff().dropna()
    return d.apply(zs), diffed


def granger(df: pd.DataFrame, exog: pd.DataFrame | None, maxlag: int) -> dict:
    """VAR on [parl, cit] (+ volume controls); F-tests in both directions."""
    d, diffed = prepare(df.join(exog) if exog is not None else df)
    endog, ex = d[["parl", "cit"]], (d.drop(columns=["parl", "cit"]) if exog is not None else None)
    if len(endog) < 4 * maxlag + 10:
        return {}
    p = max(1, VAR(endog, exog=ex).select_order(maxlags=maxlag).aic)
    res = VAR(endog, exog=ex).fit(p)
    out = {"n": len(endog), "lag": p, "diffed": diffed}
    for caused, causing in [("cit", "parl"), ("parl", "cit")]:
        t = res.test_causality(caused, causing, kind="f")
        out[f"{causing}->{caused}_F"] = t.test_statistic
        out[f"{causing}->{caused}_p"] = t.pvalue
    return out


def prewhitened_ccf(df: pd.DataFrame, L: int) -> pd.Series:
    """corr(parl_t, cit_{t+k}) after removing each series' own AR dynamics.
    k > 0: parliament leads; k < 0: citizens lead."""
    d, _ = prepare(df)
    if len(d) < 2 * L + 10:
        s = pd.Series(np.nan, index=range(-L, L + 1)); s.attrs["n"] = len(d)
        return s
    res = {}
    for c in ["parl", "cit"]:
        sel = ar_select_order(d[c].values, maxlag=4, ic="aic")
        res[c] = pd.Series(sel.model.fit().resid if sel.ar_lags else d[c].values[0:])
    n = min(len(res["parl"]), len(res["cit"]))
    x, y = res["parl"].values[-n:], res["cit"].values[-n:]
    vals = {k: np.corrcoef(x[max(0, -k):n - max(0, k)], y[max(0, k):n - max(0, -k)])[0, 1]
            for k in range(-L, L + 1)}
    s = pd.Series(vals)
    s.attrs["n"] = n
    return s


def event_deviation(s: pd.Series, date: pd.Timestamp, pre=8, window=(-4, 8)) -> pd.Series:
    """Deviation (in SD of the series) from the mean of the `pre` periods before the event."""
    idx = s.index.get_indexer([date], method="bfill")[0]
    if idx < pre or idx + window[1] >= len(s):
        return pd.Series(np.nan, index=range(window[0], window[1] + 1))
    base = s.iloc[idx - pre:idx].mean()
    return pd.Series([s.iloc[idx + k] - base for k in range(window[0], window[1] + 1)],
                     index=range(window[0], window[1] + 1))


def event_test(s: pd.Series, n_placebo=1000) -> tuple[pd.DataFrame, float, float]:
    """Mean |post-event deviation| (k = 0..4) across real events vs random-date placebo."""
    ev = pd.DataFrame({d: event_deviation(s, pd.Timestamp(d)) for d in EVENTS})
    stat = ev.loc[0:4].abs().mean().mean()
    ev_dates = [pd.Timestamp(d) for d in EVENTS]
    pool = [d for d in s.index[8:-9] if all(abs((d - e).days) > 28 for e in ev_dates)]
    null = []
    for _ in range(n_placebo):
        dates = rng.choice(pool, size=len(EVENTS), replace=False)
        null.append(pd.DataFrame({i: event_deviation(s, pd.Timestamp(d)) for i, d in enumerate(dates)})
                    .loc[0:4].abs().mean().mean())
    return ev, stat, float(np.mean(np.array(null) >= stat))


def add_events(ax) -> None:
    for d, lab in EVENTS.items():
        ax.axvline(pd.Timestamp(d), color="0.6", ls=":", lw=1)
        ax.text(pd.Timestamp(d), ax.get_ylim()[1], lab, rotation=90, va="top", ha="right", fontsize=7, color="0.4")


# --------------------------------------------------------------------------- main
def main() -> None:
    S = {f: pd.read_csv(DATA / f"series_{f}.csv", index_col="date", parse_dates=True) for f in CFG}
    if "cit_all_V" not in S["weekly"]:
        raise SystemExit("no citizen series: run fetch_petitions.py then build_series.py")
    emo = pd.read_csv(DATA / "emobank_validation.csv")
    # validity judged at the aggregation level of the analysis (documents of >= 10 sentences);
    # sentence-level r is reported too. Amendment to the initial rule, stated in RESULTS.md.
    valid = {d: float(emo.query("genre == 'documents>=10' and dim == @d")["pearson"].iloc[0]) >= 0.3
             for d in DIMS}
    trends_cols = [c for c in S["weekly"] if c.startswith("trends_")]

    # ---- figure: volumes
    w = S["weekly"]
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(w.index, w["parl_all_n"], color=COL["parl"], label="discours / semaine")
    ax.plot(w.index, w["cit_all_n"], color=COL["cit"], label="pétitions ouvertes / semaine")
    ax.legend(); add_events(ax); ax.set_title("Volumes (UK)")
    fig.tight_layout(); fig.savefig(FIGS / "09_volumes.png", dpi=130); plt.close(fig)

    rows, ccfs, events = [], {}, []
    for topic in TOPICS:
        for dim in DIMS:
            # ---- figure: overlaid z-scored series (4-week rolling mean for readability)
            fig, ax = plt.subplots(figsize=(12, 4))
            for who in ["parl", "cit"]:
                s = zs(w[f"{who}_{topic}_{dim}"])
                ax.plot(s.index, s, color=COL[who], alpha=.25, lw=.8)
                ax.plot(s.index, s.rolling(4, min_periods=2).mean(), color=COL[who], lw=1.8,
                        label={"parl": "Communes", "cit": "Pétitions"}[who])
            for c in trends_cols:
                ax.plot(w.index, zs(w[c]), color=COL["trends"], lw=1, label=c)
            ax.legend(loc="lower left"); add_events(ax)
            ax.set_title(f"{DIM_LABEL[dim]} ({topic}) — z-scores, moyenne mobile 4 semaines")
            fig.tight_layout(); fig.savefig(FIGS / f"10_series_{topic}_{dim}.png", dpi=130); plt.close(fig)

            for freq, cfg in CFG.items():
                s = S[freq]
                pair = s[[f"parl_{topic}_{dim}", f"cit_{topic}_{dim}"]].set_axis(["parl", "cit"], axis=1)
                exog = np.log1p(s[[f"parl_{topic}_n", f"cit_{topic}_n"]]).set_axis(["log_n_parl", "log_n_cit"], axis=1)
                g = granger(pair, exog, cfg["maxlag"])
                plac = pair.assign(cit=pair["cit"].shift(cfg["shift"]))
                gp = granger(plac, exog, cfg["maxlag"])
                rows.append({"topic": topic, "dim": dim, "freq": freq, **g,
                             "placebo_parl->cit_p": gp.get("parl->cit_p"),
                             "placebo_cit->parl_p": gp.get("cit->parl_p")})
                ccfs[(topic, dim, freq)] = prewhitened_ccf(pair, cfg["ccf"])

            # ---- event study (weekly)
            for who in ["parl", "cit"] + (trends_cols if dim == "V" else []):
                col = f"{who}_{topic}_{dim}" if who in ("parl", "cit") else who
                if who not in ("parl", "cit") and topic != "all":
                    continue
                ev, stat, p = event_test(zs(w[col]).interpolate(limit=2))
                peak = ev.loc[0:8].abs().apply(lambda c: c.idxmax() if c.notna().any() else np.nan)
                events.append({"topic": topic, "dim": dim, "series": who, "mean_abs_dev_0_4": stat,
                               "placebo_p": p, "mean_peak_week": peak.mean(), **{f"peak_{d}": k for d, k in peak.items()}})
                if who in ("parl", "cit"):
                    ev.to_csv(DATA / f"event_{topic}_{dim}_{who}.csv")

    res = pd.DataFrame(rows)
    pcols = ["parl->cit_p", "cit->parl_p"]
    flat = res[pcols].values.ravel()
    ok = ~np.isnan(flat.astype(float))
    holm = np.full(flat.shape, np.nan)
    holm[ok] = multipletests(flat[ok].astype(float), method="holm")[1]
    holm = holm.reshape(-1, 2)
    res["parl->cit_p_holm"], res["cit->parl_p_holm"] = holm[:, 0], holm[:, 1]
    res.to_csv(DATA / "results.csv", index=False)
    ev_df = pd.DataFrame(events)
    ev_df.to_csv(DATA / "event_study.csv", index=False)

    # ---- figures: CCF and event study
    for topic in TOPICS:
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharey=True)
        for i, dim in enumerate(DIMS):
            for j, freq in enumerate(CFG):
                c = ccfs[(topic, dim, freq)]; ax = axes[i, j]
                ax.bar(c.index, c.values, color=["#1f4e9c" if k < 0 else "#c0392b" for k in c.index])
                ax.axhline(1.96 / np.sqrt(c.attrs["n"]), ls="--", c="k", lw=.8)
                ax.axhline(-1.96 / np.sqrt(c.attrs["n"]), ls="--", c="k", lw=.8)
                ax.set_title(f"{DIM_LABEL[dim]} – {freq} (n={c.attrs['n']})", fontsize=9)
        fig.suptitle(f"CCF pré-blanchie ({topic}) — k>0 : le parlement précède ; k<0 : les citoyens précèdent")
        fig.tight_layout(); fig.savefig(FIGS / f"11_ccf_{topic}.png", dpi=130); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        for ax, dim in zip(axes, DIMS):
            for who in ["parl", "cit"]:
                ev = pd.read_csv(DATA / f"event_{topic}_{dim}_{who}.csv", index_col=0)
                m, se = ev.mean(axis=1), ev.std(axis=1) / np.sqrt(ev.notna().sum(axis=1))
                ax.plot(m.index, m, color=COL[who], marker="o", label={"parl": "Communes", "cit": "Pétitions"}[who])
                ax.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=COL[who], alpha=.15)
            ax.axvline(0, c="k", lw=.8); ax.axhline(0, c="k", lw=.5)
            ax.set_title(f"{DIM_LABEL[dim]} ({topic})"); ax.set_xlabel("semaines depuis l'événement")
        axes[0].set_ylabel("écart à la base (SD)"); axes[0].legend()
        fig.tight_layout(); fig.savefig(FIGS / f"12_event_study_{topic}.png", dpi=130); plt.close(fig)

    # ---- secondary: public ATTENTION (Google Trends) vs emotion series (own Holm family)
    sec = []
    for tc in trends_cols:
        for target in ["parl_all_V", "parl_all_A", "cit_all_V"]:
            for freq, cfg in CFG.items():
                s = S[freq]
                pair = s[[target, tc]].set_axis(["parl", "cit"], axis=1)  # 'cit' slot = Trends
                g = granger(pair, None, cfg["maxlag"])
                if g:
                    sec.append({"trends": tc, "emotion": target, "freq": freq, "n": g["n"], "lag": g["lag"],
                                "emotion->trends_p": g["parl->cit_p"], "trends->emotion_p": g["cit->parl_p"]})
    if sec:
        sec = pd.DataFrame(sec)
        ps = sec[["emotion->trends_p", "trends->emotion_p"]].values.ravel()
        h = multipletests(ps, method="holm")[1].reshape(-1, 2)
        sec["emotion->trends_p_holm"], sec["trends->emotion_p_holm"] = h[:, 0], h[:, 1]
        sec.to_csv(DATA / "results_trends.csv", index=False)
        print("\nGoogle Trends (attention) vs émotion :")
        print(sec.round(3).to_string(index=False))

    # ---- verdict, by the pre-registered rules
    lines = []
    for topic in TOPICS:
        for dim in DIMS:
            r = res[(res.topic == topic) & (res.dim == dim)].set_index("freq")
            found = []
            for d in ["parl->cit", "cit->parl"]:
                sig = all(f in r.index and r.loc[f, f"{d}_p_holm"] < .05 for f in CFG)
                plac_ok = all(f in r.index and not (r.loc[f, f"placebo_{d}_p"] < .05) for f in CFG)
                if sig and plac_ok and valid[dim]:
                    found.append(d)
            e = ev_df[(ev_df.topic == topic) & (ev_df.dim == dim) & ev_df.series.isin(["parl", "cit"])]
            coreact = len(e) == 2 and (e.placebo_p < .05).all()
            if found:
                v = "INFLUENCE (Granger) : " + ", ".join(found)
            elif coreact and valid[dim]:
                v = "CO-RÉACTION aux événements sans précédence"
            else:
                why = []
                if not valid[dim]:
                    why.append(f"instrument non validé (EmoBank r < .3 pour {DIM_LABEL[dim]})")
                if not any(r[f"{d}_p_holm"].lt(.05).any() for d in ["parl->cit", "cit->parl"]):
                    why.append("aucun Granger significatif après Holm")
                elif not found:
                    why.append("Granger non robuste (fréquence ou placebo)")
                if not coreact:
                    why.append("effets d'événement non distincts du placebo pour au moins une série")
                v = "NON CONCLUANT : " + " ; ".join(why)
            lines.append(f"[{topic:6s} | {DIM_LABEL[dim]:8s}] {v}")
    txt = "\n".join(lines)
    (DATA / "verdict.txt").write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(ev_df[["topic", "dim", "series", "mean_abs_dev_0_4", "placebo_p", "mean_peak_week"]].round(3).to_string(index=False))
    print("\n" + txt)


if __name__ == "__main__":
    main()
