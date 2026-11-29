# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 9 - results register (triage for the deliverables) + data export for the interactive mock-up.

    python topics/09_export.py

Outputs: topics/results_register.csv, topics/viz/data.json (aggregated data only, no text)
Status: 'titre' (paper + video), 'appui' (paper), 'annexe/limite', 'écarté' (with reason).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import DATA, EVENTS, ROOT

LABEL = {"assemblee": "Assemblée nationale", "senat": "Sénat", "uk_commons": "House of Commons",
         "us_congress": "US Congress"}


def register() -> pd.DataFrame:
    rows = []
    dec = pd.read_csv(DATA / "decomposition.csv")
    for r in dec.itertuples():
        share_within = r.within / r.dE if r.dE else np.nan
        rows.append({"hypothese": "H1", "resultat": f"Décomposition {LABEL[r.source]} {r.period0} → {r.period1}",
                     "chiffre": f"ΔE = {r.dE:+.4f} ({r.dE / r.E0:+.1%}) ; composition {r.composition:+.4f} ; "
                                f"intra-sujet {r.within:+.4f}", "p": "", "p_holm": "", "p_placebo": "",
                     "robustesse": "identité comptable vérifiée",
                     "statut": "titre" if r.source == "us_congress" else "appui",
                     "note": f"part intra-sujet = {share_within:.0%}" if pd.notna(share_within) else ""})
    tr = pd.read_csv(DATA / "within_trends.csv")
    for r in tr.itertuples():
        if r.status == "insufficient data":
            continue
        statut = {"main": "appui"}.get(r.status, "annexe/limite")
        if r.status == "main" and r.topic == "sante":
            statut = "titre"
        rows.append({"hypothese": "H1", "resultat": f"Tendance intra-sujet {r.topic} — {LABEL[r.source]}",
                     "chiffre": f"{r.slope_sd_units:+.2f} ET/décennie ({r.n_months} mois)", "p": round(r.p, 4),
                     "p_holm": round(r.p_holm, 4), "p_placebo": "",
                     "robustesse": f"sans mots du sujet: corr={getattr(r, 'corr_full_excl', np.nan):.2f}"
                     if pd.notna(getattr(r, "corr_full_excl", np.nan)) else "contrôle lexical impossible (FR)",
                     "statut": statut, "note": r.status})
    pr = DATA / "panel_results.csv"
    if pr.exists():
        pres = pd.read_csv(pr)
        for r in pres.itertuples():
            h = "H2" if r.public == "trends_z" else "H3"
            statut = {"main": "titre", "suggestive": "appui", "no effect": "appui"}[r.status]
            ci = f"IC95 [{r.b - 1.96 * r.se:+.3f} ; {r.b + 1.96 * r.se:+.3f}]"
            rows.append({"hypothese": h, "resultat": f"{r.direction} : {r.public} → {r.parl_var}" if r.direction ==
                         "public->parl" else f"{r.direction} : {r.parl_var} → {r.public}",
                         "chiffre": f"β = {r.b:+.3f} ET, {ci}, n = {r.n}", "p": round(r.p, 4),
                         "p_holm": round(r.p_holm, 4), "p_placebo": r.p_placebo,
                         "robustesse": f"même signe {r.robust_same_sign}", "statut": statut, "note": r.status})
    ai = DATA / "check_08.txt"
    if ai.exists():
        rows.append({"hypothese": "H4", "resultat": "Choc ChatGPT : part des discours IA",
                     "chiffre": "2 à 4 discours IA par trimestre et parlement", "p": "", "p_holm": "",
                     "p_placebo": "", "robustesse": "porte de volume non franchie",
                     "statut": "annexe/limite", "note": "descriptif seulement (pré-enregistré)"})
    rows.append({"hypothese": "pilote", "resultat": "Pétitions UK 2015-2019 vs Communes (Granger)",
                 "chiffre": "aucun test significatif après Holm", "p": "", "p_holm": "", "p_placebo": "",
                 "robustesse": "", "statut": "annexe/limite", "note": "opinion/RESULTS.md ; manque de puissance"})
    reg = pd.DataFrame(rows)
    reg.to_csv(ROOT / "results_register.csv", index=False, encoding="utf-8-sig")
    return reg


def viz_data() -> dict:
    tr = pd.read_csv(DATA / "within_trends.csv")
    p = pd.read_csv(DATA / "panel.csv", parse_dates=["month"])
    p = p[p.topic != "ai_strict"]
    cols = [c for c in ["emo_intensity", "emo_valence", "share", "n", "trends", "press_att", "press_tone"] if c in p]
    series = {}
    for (src, t), g in p.groupby(["source", "topic"]):
        g = g.sort_values("month")
        series[f"{src}|{t}"] = {"month": g["month"].dt.strftime("%Y-%m").tolist(),
                                **{c: [None if pd.isna(v) else round(float(v), 5) for v in g[c]] for c in cols}}
    dec = pd.read_csv(DATA / "decomposition.csv")
    yearly = pd.read_csv(DATA / "decomposition_yearly.csv")
    out = {
        "parliaments": LABEL,
        "matrix": tr[["source", "topic", "n_months", "slope_sd_units", "ci_low", "ci_high", "p_holm", "status"]]
        .replace({np.nan: None}).to_dict(orient="records"),
        "series": series,
        "decomposition": dec.replace({np.nan: None}).to_dict(orient="records"),
        "decomposition_yearly": yearly.replace({np.nan: None}).to_dict(orient="records"),
        "events": [{"date": d, "label": l} for d, l in EVENTS.items()],
    }
    if (DATA / "panel_results.csv").exists():
        out["panel"] = pd.read_csv(DATA / "panel_results.csv").replace({np.nan: None}).to_dict(orient="records")
    if (DATA / "ai_case.csv").exists():
        a = pd.read_csv(DATA / "ai_case.csv")
        out["ai_case"] = a.replace({np.nan: None}).to_dict(orient="records")
    (ROOT / "viz").mkdir(exist_ok=True)
    (ROOT / "viz" / "data.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    reg = register()
    print(reg[["hypothese", "resultat", "chiffre", "statut"]].to_string(index=False))
    out = viz_data()
    print(f"\nviz/data.json: {len(out['series'])} series, {len(out['matrix'])} matrix cells")


if __name__ == "__main__":
    main()
