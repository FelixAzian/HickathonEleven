# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 15 - does press EMOTION on a topic move with parliamentary emotion / style on that topic?
(exploratory, not pre-registered)

    python topics/15_press_parl_emotion.py

Press: GDELT average tone per topic x country x month (2017+), sign flipped -> press NEGATIVITY.
Parliament (team themes mapped to the GDELT topics), monthly mean per parliament x theme (>= 20 speeches):
  tension (Lou's score), valence, exclamation density, question density, confrontation density,
  chahut (Assemblée only).
Model: y_z(p,k,t) = b * press_neg_z(k,t-L) + FE(parliament x theme) + FE(parliament x month), L = 0 and 1,
clustered SE by parliament x theme; placebo = permute topics within country x month (200 draws).
'Sensitive months': top decile of press negativity vs other months, circular-shift placebo.
Outputs: data/press_parl_emotion.csv, data/press_parl_peaks.csv, data/check_15.txt
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd

from common import COUNTRY, DATA, EXTERNAL, REPO, ROOT

spec = importlib.util.spec_from_file_location("pm", ROOT / "07_panel_models.py")
PM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PM)
rng = np.random.default_rng(3)
MAP = {"th_04": "immigration", "th_06": "climat", "th_05": "europe", "th_07": "sante", "th_01": "economie",
       "th_10": "ia_numerique"}
STYLE = ["exclamation_density", "question_density", "en_confrontation_density"]
YS = ["tension", "valence", *STYLE, "chahut"]


def build() -> pd.DataFrame:
    d = pd.read_csv(DATA / "corpus_themes.csv", parse_dates=["date"],
                    usecols=["id", "date", "source", "nrc_V_mean", "chahut", *MAP])
    d = d.merge(pd.read_csv(DATA / "tension.csv", usecols=["id", "tension_cpca"]), on="id")
    parts = [pd.read_csv(REPO / "data" / f, usecols=["id", *STYLE]) for f in ("x_train_final.csv", "x_test_final.csv")]
    d = d.merge(pd.concat(parts).drop_duplicates("id"), on="id", how="left")
    d = d.rename(columns={"tension_cpca": "tension", "nrc_V_mean": "valence"})
    d["chahut"] = d["chahut"].astype(float).where(d["source"] == "assemblee")
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
    d = d[d["month"] >= "2017-01-01"]
    rows = []
    for th, topic in MAP.items():
        g = d[d[th]].groupby(["source", "month"])
        x = g[YS].mean()
        x["n"] = g.size()
        x = x[x["n"] >= 20].reset_index()
        x["topic"] = topic
        rows.append(x)
    p = pd.concat(rows)
    p["country"] = p["source"].map(COUNTRY)
    gd = pd.read_csv(EXTERNAL / "gdelt_monthly.csv", parse_dates=["month"])
    gd["press_neg"] = -gd["tone"]
    p = p.merge(gd[["topic", "country", "month", "press_neg", "attention"]], on=["topic", "country", "month"],
                how="left")
    for c in [*YS, "press_neg"]:
        p[f"{c}_z"] = p.groupby(["source", "topic"])[c].transform(lambda s: (s - s.mean()) / s.std())
    return p.sort_values(["source", "topic", "month"])


def models(p, lines):
    p = PM.add_lags(p, ["press_neg_z", *[f"{y}_z" for y in YS]], lags=(1,))
    p["pk"] = p["source"] + "|" + p["topic"]
    p["pt"] = p["source"] + "|" + p["month"].astype(str)
    p["one"] = 0.0  # dummy 'lagged DV' slot for the contemporaneous model
    rows = []
    for y in YS:
        yz = f"{y}_z"
        for lag, x, ylag in (("same month", "press_neg_z", "one"), ("next month", "press_neg_z_l1", f"{yz}_l1")):
            dd = p.dropna(subset=[yz, x])
            if ylag != "one":
                dd = dd.dropna(subset=[ylag])
            if len(dd) < 100 or dd["pk"].nunique() < 3:
                continue
            Z = PM.demean2(dd, [yz, x] + ([ylag] if ylag != "one" else []), "pk", "pt")
            beta, se, G = PM.ols_cluster(Z[:, 0], Z[:, 1:], dd["pk"].to_numpy(), dd["pk"].nunique() + dd["pt"].nunique())
            from scipy.stats import t as tdist
            pval = 2 * tdist.sf(abs(beta[0] / se[0]), G - 1)
            null = []
            for _ in range(200):
                q = p.assign(**{x: PM.permuted(p, x)}).dropna(subset=[yz, x])
                if ylag != "one":
                    q = q.dropna(subset=[ylag])
                Zq = PM.demean2(q, [yz, x] + ([ylag] if ylag != "one" else []), "pk", "pt", iters=20, tol=1e-6)
                null.append(np.linalg.lstsq(Zq[:, 1:], Zq[:, 0], rcond=None)[0][0])
            rows.append({"parl_var": y, "timing": lag, "b": beta[0], "se": se[0], "p": pval,
                         "p_placebo": float(np.mean(np.abs(null) >= abs(beta[0]))), "n": len(dd), "pairs": G})
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    from statsmodels.stats.multitest import multipletests
    r["p_holm"] = multipletests(r["p"], method="holm")[1]
    r.to_csv(DATA / "press_parl_emotion.csv", index=False)
    lines += ["Press NEGATIVITY (z) -> parliamentary variable (z), two-way FE:", r.round(4).to_string(index=False), ""]
    return r


def sensitive(p, lines):
    out = []
    for y in YS:
        def diff(shift):
            v = []
            for _, g in p.dropna(subset=["press_neg_z", f"{y}_z"]).groupby(["source", "topic"]):
                if len(g) < 24:
                    continue
                s = g["press_neg_z"].to_numpy()
                if shift:
                    s = np.roll(s, int(rng.integers(6, len(s) - 6)))
                hi = s >= np.quantile(s, .9)
                v.append(g[f"{y}_z"].to_numpy()[hi].mean() - g[f"{y}_z"].to_numpy()[~hi].mean())
            return np.mean(v) if v else np.nan, len(v)
        obs, n = diff(False)
        null = np.array([diff(True)[0] for _ in range(500)])
        out.append({"parl_var": y, "diff_sd": obs, "pairs": n, "p_shift": float(np.mean(np.abs(null) >= abs(obs))),
                    "null_lo": np.nanquantile(null, .025), "null_hi": np.nanquantile(null, .975)})
    r = pd.DataFrame(out)
    r.to_csv(DATA / "press_parl_peaks.csv", index=False)
    lines += ["Most NEGATIVE press months (top decile within pair) minus other months:", r.round(4).to_string(index=False), ""]


def main() -> None:
    p = build()
    p.to_csv(DATA / "press_parl_panel.csv", index=False)
    lines = [f"panel: {len(p)} rows, pairs with press tone: "
             f"{p.dropna(subset=['press_neg']).groupby(['source', 'topic']).ngroups}",
             p.dropna(subset=["press_neg"]).groupby(["source", "topic"]).size().unstack().to_string(), ""]
    print("\n".join(lines), flush=True)
    models(p, lines)
    sensitive(p, lines)
    (DATA / "check_15.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
