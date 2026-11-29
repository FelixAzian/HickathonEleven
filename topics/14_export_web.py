# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 14 - aggregated data for the interactive web page (graphs 1 and 3). No speech text.

    python topics/14_export_web.py

Outputs:
  topics/viz/graph1_topics.json  one record per topic x parliament: tension / valence / arousal / intensity
                                 (z vs the average speech of the same parliament, with SE), n speeches, share;
                                 plus country-level means (France = mean of Assemblée and Sénat), the variance
                                 shares (topic vs parliament) and the Assemblée chahut ratios.
  topics/viz/graph3_peaks.json   attention-peak results (press, citizens) with placebo bands.
  topics/viz/graph1_topics.csv   same records as a flat table.
"""
from __future__ import annotations

import json

import pandas as pd

from common import DATA, ROOT

THEME_EN = {"Économie & emploi": "Economy & jobs", "Finances publiques": "Public finances",
            "Retraites & social": "Pensions & welfare", "Immigration & asile": "Immigration & asylum",
            "Europe & souveraineté": "Europe & sovereignty", "Climat & énergie": "Climate & energy",
            "Santé & crise sanitaire": "Health & pandemic", "Institutions & démocratie": "Institutions & democracy",
            "International & défense": "Foreign affairs & defence", "Numérique, IA & info": "Digital, AI & media"}
PARL = {"assemblee": ("French Assemblée nationale", "France"), "senat": ("French Sénat", "France"),
        "uk_commons": ("UK House of Commons", "UK"), "us_congress": ("US Congress", "US")}


def r(x, k=4):
    return None if pd.isna(x) else round(float(x), k)


def main() -> None:
    out = ROOT / "viz"
    out.mkdir(exist_ok=True)
    m = pd.read_csv(DATA / "map_theme.csv")
    m["topic"] = m["name"].map(THEME_EN)
    m["parliament"] = m["source"].map(lambda s: PARL[s][0])
    m["country"] = m["source"].map(lambda s: PARL[s][1])
    keep = {"zT": "tension", "zV": "valence", "zA": "arousal", "zI": "intensity"}
    recs = []
    for _, x in m.iterrows():
        rec = {"topic": x["topic"], "topic_fr": x["name"], "parliament_id": x["source"],
               "parliament": x["parliament"], "country": x["country"], "n_speeches": int(x["n"]),
               "share_of_speeches": r(x["share"])}
        for k, v in keep.items():
            rec[v] = r(x[k])
            rec[v + "_se"] = r(x[k + "_se"])
        recs.append(rec)
    flat = pd.DataFrame(recs)
    flat.to_csv(out / "graph1_topics.csv", index=False, encoding="utf-8")

    tm = m.groupby("name")["zT"].transform("mean")
    pm = m.groupby("source")["zT"].transform("mean")
    tot = ((m.zT - m.zT.mean()) ** 2).sum()
    country = m.groupby(["topic", "country"])["zT"].mean().unstack().round(4)
    ch = pd.read_csv(DATA / "chahut_theme.csv")
    ch["topic"] = ch["name"].map(THEME_EN)
    g1 = {
        "metric": "Political tension score (Lou's constrained PCA on nrc_V_mean, nrc_A_mean, nrc_D_mean, "
                  "ctx_negative_high_arousal_fraction, en_confrontation_density, en_cooperation_density), "
                  "z-scored within parliament: 0 = average speech of the same parliament, unit = 1 SD.",
        "variance_share": {"topic": r(((tm - m.zT.mean()) ** 2).sum() / tot, 3),
                           "parliament": r(((pm - m.zT.mean()) ** 2).sum() / tot, 3)},
        "topic_order": m.groupby("topic")["zT"].mean().sort_values(ascending=False).index.tolist(),
        "records": recs,
        "country_means": {t: {c: r(v) for c, v in row.items()} for t, row in country.iterrows()},
        "chahut_assemblee": [{"topic": x["topic"], "ratio": r(x["ratio"], 3), "rate": r(x["chahut"]),
                              "ci_low": r(x["lo"]), "ci_high": r(x["hi"]), "n_speeches": int(x["n"])}
                             for _, x in ch.iterrows()],
        "notes": ["Part of the gap between topics comes from each topic's own vocabulary (UK/US check without "
                  "topic words).", "Topics = team dictionary, >= 2 hits incl. >= 1 unambiguous term; precision "
                  "not audited.", "Chahut = protest stage directions, Assemblée only."],
    }
    (out / "graph1_topics.json").write_text(json.dumps(g1, ensure_ascii=False, indent=1), encoding="utf-8")

    pk = pd.read_csv(DATA / "public_peaks.csv")
    g3 = {"description": "Difference in the 10% months with the highest public attention vs other months, "
                         "within each parliament x topic pair (SD units). Placebo band = 95% of 500 time shifts.",
          "results": [{k: (r(v) if isinstance(v, float) else v) for k, v in row.items()}
                      for row in pk.to_dict(orient="records")]}
    (out / "graph3_peaks.json").write_text(json.dumps(g3, ensure_ascii=False, indent=1), encoding="utf-8")
    # graph 3 (final choice): attention memory after press peaks
    mc = pd.read_csv(DATA / "memory_curves.csv")
    me = pd.read_csv(DATA / "memory_events.csv")
    me["topic"] = me["topic"].map({"immigration": "Immigration & asylum", "climat": "Climate & energy",
                                   "europe": "Europe & sovereignty", "sante": "Health & pandemic",
                                   "securite": "Security", "economie": "Economy & jobs",
                                   "ia_numerique": "Digital, AI & media"})
    g3m = {"description": "Attention after press-attention peaks (GDELT, z >= 1.5, >= 12 months apart), 2017-2024. "
                          "Each actor's series smoothed (3-month centred mean), normalised per event: "
                          "0 = months -6..-2, 1 = the actor's own peak (months -1..+3). Half-life = months "
                          "after own peak until < 0.5.",
           "curves": [{k: (r(v) if isinstance(v, float) else v) for k, v in row.items()}
                      for row in mc.to_dict(orient="records")],
           "events": [{k: (r(v) if isinstance(v, float) else v) for k, v in row.items()}
                      for row in me.to_dict(orient="records")],
           "half_life_mean": me[me.reacted].groupby("actor")["half_life"].mean().round(2).to_dict()}
    (out / "graph3_memory.json").write_text(json.dumps(g3m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"graph1: {len(recs)} records, variance share {g1['variance_share']}; graph3: {len(pk)} results; "
          f"memory: {len(me)} event x actor rows")
    print(country.to_string())


if __name__ == "__main__":
    main()
