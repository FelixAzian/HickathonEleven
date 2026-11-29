# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 7 - H2/H3: does public attention (Trends) / press (GDELT) for a topic precede
parliamentary emotion (or topic share) on that topic, and conversely?

    python topics/07_panel_models.py [--perms 500] [--simulate]

Model (two-way FE, lagged DV, SE clustered by parliament x topic):
    y[p,k,t] = b * x[k,t-L] + r * y[p,k,t-1] + FE(p x k) + FE(p x t) + e
Forward : y = parliament (emotion or share), x = public   -> "public precedes parliament"
Reverse : y = public, x = parliament                      -> "parliament precedes public"
Placebo : within each country x month, the topic labels of the public series are permuted
          (500x) -> null distribution of b.  Holm over the 12 main tests (pre-registered).
--simulate: sanity check on synthetic data with a known effect (b = 0.3) and no effect.
Outputs: data/panel_results.csv, data/check_07.txt
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from common import DATA

rng = np.random.default_rng(0)


# --------------------------------------------------------------------------- estimator
def demean2(df: pd.DataFrame, cols: list[str], g1: str, g2: str, iters: int = 50, tol: float = 1e-8):
    """Alternating projections: residualise cols on two sets of fixed effects."""
    X = df[cols].to_numpy(float).copy()
    a, b = df[g1].to_numpy(), df[g2].to_numpy()
    for _ in range(iters):
        prev = X.copy()
        X -= pd.DataFrame(X).groupby(a).transform("mean").to_numpy()
        X -= pd.DataFrame(X).groupby(b).transform("mean").to_numpy()
        if np.abs(X - prev).max() < tol:
            break
    return X


def ols_cluster(y: np.ndarray, X: np.ndarray, cl: np.ndarray, n_fe: int):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    groups = np.unique(cl)
    for g in groups:
        s = X[cl == g].T @ u[cl == g]
        meat += np.outer(s, s)
    G, n, k = len(groups), len(y), X.shape[1] + n_fe
    adj = G / (G - 1) * (n - 1) / max(n - k, 1)
    V = adj * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.diag(V)), G


def fit(df: pd.DataFrame, y: str, x: str, ylag: str):
    d = df.dropna(subset=[y, x, ylag])
    if len(d) < 100 or d["pk"].nunique() < 4:
        return None
    Z = demean2(d, [y, x, ylag], "pk", "pt")
    beta, se, G = ols_cluster(Z[:, 0], Z[:, 1:], d["pk"].to_numpy(), d["pk"].nunique() + d["pt"].nunique())
    from scipy.stats import t as tdist
    tstat = beta[0] / se[0]
    return {"b": beta[0], "se": se[0], "p": 2 * tdist.sf(abs(tstat), G - 1), "n": len(d), "clusters": G,
            "rho": beta[1]}


def beta_only(d: pd.DataFrame, y: str, x: str, ylag: str) -> float:
    Z = demean2(d, [y, x, ylag], "pk", "pt", iters=20, tol=1e-6)
    return np.linalg.lstsq(Z[:, 1:], Z[:, 0], rcond=None)[0][0]


# --------------------------------------------------------------------------- data prep
def add_lags(p: pd.DataFrame, cols: list[str], lags=(1, 2, 3)) -> pd.DataFrame:
    p = p.sort_values(["source", "topic", "month"]).copy()
    g = p.groupby(["source", "topic"])
    for c in cols:
        for L in lags:
            # only a true lag if the previous row is exactly L months earlier
            prev_m = g["month"].shift(L)
            ok = (p["month"] - prev_m).dt.days.between(28 * L, 31 * L)
            p[f"{c}_l{L}"] = g[c].shift(L).where(ok)
    return p


def permuted(p: pd.DataFrame, col: str) -> pd.Series:
    """Permute the public series across topics within each country x month (one value per topic)."""
    u = p[["country", "month", "topic", col]].drop_duplicates(["country", "month", "topic"])
    u = u.assign(r=rng.random(len(u))).sort_values(["country", "month", "r"])
    u["perm"] = u.groupby(["country", "month"])[col].transform(lambda s: s.sample(frac=1, random_state=int(rng.integers(1e9))).to_numpy())
    return p.merge(u[["country", "month", "topic", "perm"]], on=["country", "month", "topic"], how="left")["perm"].to_numpy()


def run(p: pd.DataFrame, n_perm: int) -> pd.DataFrame:
    pub = [c for c in ["trends_z", "press_att_z", "press_tone_z"] if c in p and p[c].notna().any()]
    parl = ["emo_intensity_z", "share_z"]
    p = add_lags(p, pub + parl + (["emo_excl_z"] if "emo_excl_z" in p else []))
    p["pk"] = p["source"] + "|" + p["topic"]
    p["pt"] = p["source"] + "|" + p["month"].astype(str)
    rows = []
    for x in pub:
        for y in parl:
            for direction in ["public->parl", "parl->public"]:
                yy, xx = (y, f"{x}_l1") if direction == "public->parl" else (x, f"{y}_l1")
                ylag = f"{yy}_l1"
                r = fit(p, yy, xx, ylag)
                if r is None:
                    continue
                row = {"public": x, "parl_var": y, "direction": direction, **r}
                # placebo: permute topic labels of the public series
                d = p.dropna(subset=[yy, xx, ylag]).copy()
                null = []
                for _ in range(n_perm):
                    perm_col = x if direction == "parl->public" else f"{x}_l1"
                    dd = p.assign(**{perm_col: permuted(p, perm_col)}).dropna(subset=[yy, xx, ylag])
                    if direction == "parl->public":  # permuted DV: lag must follow
                        dd = dd.assign(**{ylag: dd[ylag]})
                    null.append(beta_only(dd, yy, xx, ylag))
                null = np.array(null)
                row["p_placebo"] = float(np.mean(np.abs(null) >= abs(r["b"]))) if n_perm else np.nan
                # robustness: lags 2 and 3, without 2020-21, without lagged DV
                rob = {}
                for L in (2, 3):
                    xl = f"{x}_l{L}" if direction == "public->parl" else f"{y}_l{L}"
                    rr = fit(p, yy, xl, ylag)
                    rob[f"b_lag{L}"] = rr["b"] if rr else np.nan
                rr = fit(p[~p["month"].dt.year.isin([2020, 2021])], yy, xx, ylag)
                rob["b_nocovid"] = rr["b"] if rr else np.nan
                if y == "emo_intensity_z" and "emo_excl_z" in p:
                    if direction == "public->parl":
                        rr = fit(p, "emo_excl_z", xx, "emo_excl_z_l1")
                    else:
                        rr = fit(p, yy, "emo_excl_z_l1", ylag)
                    rob["b_excl_topic_words"] = rr["b"] if rr else np.nan
                by_parl = {}
                for src, g in p.groupby("source"):
                    rr = fit(g, yy, xx, ylag)
                    by_parl[src] = rr["b"] if rr else np.nan
                row.update(rob)
                row.update({f"b_{k}": v for k, v in by_parl.items()})
                checks = [rob.get("b_lag2"), rob.get("b_nocovid"), rob.get("b_excl_topic_words"),
                          np.nanmedian(list(by_parl.values()))]
                checks = [c for c in checks if c is not None and not np.isnan(c)]
                row["robust_same_sign"] = f"{sum(np.sign(c) == np.sign(r['b']) for c in checks)}/{len(checks)}"
                rows.append(row)
                print(f"{direction:13s} {x:13s} {y:16s} b={r['b']:+.3f} p={r['p']:.3f} "
                      f"placebo={row['p_placebo']:.3f} n={r['n']} rob={row['robust_same_sign']}", flush=True)
    res = pd.DataFrame(rows)
    if len(res):
        res["p_holm"] = multipletests(res["p"], method="holm")[1]

        def status(r):
            k, n = map(int, r["robust_same_sign"].split("/"))
            if r["p_holm"] < .05 and r["p_placebo"] < .05 and k >= min(3, n):
                return "main"
            if r["p"] < .05:
                return "suggestive"
            return "no effect"
        res["status"] = res.apply(status, axis=1)
    return res


def simulate() -> None:
    """Synthetic panel with known b: check recovery and placebo calibration."""
    for b_true in (0.3, 0.0):
        rows = []
        for src in ["A", "B", "C", "D"]:
            for k in range(7):
                x = rng.normal(size=120).cumsum() * .1 + rng.normal(size=120)
                y = np.zeros(120)
                for t in range(1, 120):
                    y[t] = 0.3 * y[t - 1] + b_true * x[t - 1] + rng.normal()
                m = pd.date_range("2010-01-01", periods=120, freq="MS")
                rows.append(pd.DataFrame({"source": src, "topic": f"t{k}", "country": src, "month": m,
                                          "emo_intensity_z": y, "share_z": rng.normal(size=120), "trends_z": x}))
        p = pd.concat(rows)
        res = run(p, n_perm=100)
        r = res[(res.direction == "public->parl") & (res.parl_var == "emo_intensity_z")].iloc[0]
        print(f"SIMULATION b_true={b_true}: b_hat={r['b']:+.3f} p={r['p']:.3f} p_placebo={r['p_placebo']:.3f}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=500)
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    if a.simulate:
        simulate()
        return
    p = pd.read_csv(DATA / "panel.csv", parse_dates=["month"])
    p = p[p["pair_ok"] & (p["topic"] != "ai_strict")]
    res = run(p, a.perms)
    res.to_csv(DATA / "panel_results.csv", index=False)
    txt = res.round(4).to_string(index=False)
    (DATA / "check_07.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
