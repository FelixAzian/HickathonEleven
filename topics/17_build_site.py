# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 17 - build docs/data.js, the single data file of the GitHub Pages site (docs/index.html).

    python topics/17_build_site.py                          # uses topics/viz/*.json as they are
    python topics/17_build_site.py --lou-results ../results # also converts Lou's exact outputs

Inputs (aggregates only, no speech text):
  topics/viz/graph1_topics.json   graph "topics"  (exact, from 14_export_web.py)
  topics/viz/graph3_memory.json   graph "memory"  (exact, from 16_memory.py)
  topics/viz/lou_pca.json         the Anger Score correlation circles   } read off Lou's figures until
  topics/viz/lou_events.json      anger around major political events   } her CSVs are converted with
  topics/viz/lou_agriculture.json French Senate, agriculture vs the rest } --lou-results

With --lou-results DIR, the three lou_*.json files are rebuilt from Lou's script outputs:
  DIR/pca_visualization/correlations.csv          (scripts/plot_v3_pca.py)
  DIR/event_study_v3_ci/event_summary_ci.csv      (scripts/event_study_v3_ci.py)
  DIR/agriculture_longitudinal_v3/annual.csv      (scripts/agriculture_v3.py)
Each file is optional: a missing one keeps the current JSON.

The data is written as a JS file (window.SITE_DATA = ...) so that the page also works when
opened straight from disk (file://), where fetch() of a JSON file is blocked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
VIZ = ROOT / "viz"
DOCS = ROOT.parent / "docs"

EXACT_NOTE = "exact export of Lou's results"

# Lou's event names / series -> labels used on the site
EVENT_LABEL = {"Lehman": "Lehman Brothers", "Dette_italienne": "Italian debt crisis",
               "Retraites_France": "French pension strikes", "Crise_migratoire_UE": "EU migration crisis",
               "Brexit": "Brexit referendum", "COP21": "COP21 / Paris Agreement", "Covid19": "COVID-19",
               "Referendum_Italie": "Italian referendum", "Crimee": "Crimea annexation",
               "Cambridge_Analytica": "Cambridge Analytica", "Dissolution": "French dissolution"}
SERIES_LABEL = {"France": ("France", "country"), "UK": ("UK", "country"), "USA": ("USA", "country"),
                "Italy": ("Italy", "country"), "assemblee": ("National Assembly", "chamber"),
                "senat": ("Senate", "chamber")}
THEME_LABEL = {"economie/emploi": "Economy & jobs", "finances publiques": "Public finances",
               "retraites/social": "Pensions & welfare", "immigration/asile": "Immigration & asylum",
               "europe/souverainete": "Europe & sovereignty", "climat/energie": "Climate & energy",
               "sante/crise sanitaire": "Health & pandemic", "institutions/democratie": "Institutions & democracy",
               "international/defense": "Foreign affairs & defence", "numerique/ia/info": "Digital, AI & media"}


def num(x, k: int = 4):
    """Round a value for JSON, None for missing."""
    return None if x is None or pd.isna(x) else round(float(x), k)


def load(name: str) -> dict:
    return json.loads((VIZ / name).read_text(encoding="utf-8"))


def save(name: str, obj: dict) -> None:
    (VIZ / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def convert_pca(path: Path, top: int = 15) -> None:
    """correlations.csv -> lou_pca.json (keeps the variance shares, which are not in the CSV)."""
    t = pd.read_csv(path)
    old = load("lou_pca.json")
    for key, (x, y) in {"classical": ("corr_PC1", "corr_PC2"), "aligned": ("corr_V3", "corr_complement")}.items():
        t["_norm"] = (t[x] ** 2 + t[y] ** 2) ** 0.5
        sel = t.nlargest(top, "_norm")
        old[key]["features"] = [[r.feature, num(r[x], 3), num(r[y], 3)] for _, r in sel.iterrows()]
    old["source"], old["note"] = "exact", EXACT_NOTE + " (variance shares still read off the figure)"
    save("lou_pca.json", old)


def convert_events(path: Path, flt: str) -> None:
    """event_summary_ci.csv -> lou_events.json (one filter, usable rows only)."""
    t = pd.read_csv(path)
    t = t[t["filter"].eq(flt) & t["usable"].astype(bool)]
    old = load("lou_events.json")
    rows = []
    for _, r in t.iterrows():
        label, level = SERIES_LABEL.get(r.series, (r.series, "country"))
        rows.append(dict(event=EVENT_LABEL.get(r.event, r.event), date=str(r.date)[:10],
                         theme=THEME_LABEL.get(r.theme, r.theme), series=label, level=level,
                         first=dict(delta=num(r.delta_first_bin), lo=num(r.first_ci_low), hi=num(r.first_ci_high)),
                         post=dict(delta=num(r.delta_post), lo=num(r.post_ci_low), hi=num(r.post_ci_high))))
    old.update(source="exact", note=f"{EXACT_NOTE} (filter: {flt})", rows=rows)
    save("lou_events.json", old)


def convert_agriculture(path: Path) -> None:
    """annual.csv -> lou_agriculture.json."""
    t = pd.read_csv(path)
    old = load("lou_agriculture.json")
    years = []
    for year, g in t.groupby("period"):
        g = g.set_index("population")
        row = dict(year=int(year))
        for pop, key in [("agriculture", "agriculture"), ("other", "other"), ("global", "all")]:
            if pop not in g.index or not bool(g.loc[pop, "valid"]):
                row[key] = None
                continue
            r = g.loc[pop]
            row[key] = dict(mean=num(r["mean"]), lo=num(r.get("mean_ci_low")), hi=num(r.get("mean_ci_high")))
        row["n_agri"] = int(g.loc["agriculture", "n"]) if "agriculture" in g.index else 0
        row["agri_share"] = num(g["agri_share"].iloc[0])
        years.append(row)
    old.update(source="exact", note=EXACT_NOTE, years=years)
    save("lou_agriculture.json", old)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lou-results", type=Path, help="Lou's results/ folder (optional)")
    p.add_argument("--event-filter", default="min20", help="filter of event_summary_ci.csv to keep")
    a = p.parse_args()

    if a.lou_results:
        jobs = [(a.lou_results / "pca_visualization" / "correlations.csv", convert_pca),
                (a.lou_results / "event_study_v3_ci" / "event_summary_ci.csv",
                 lambda f: convert_events(f, a.event_filter)),
                (a.lou_results / "agriculture_longitudinal_v3" / "annual.csv", convert_agriculture)]
        for f, fn in jobs:
            if f.exists():
                fn(f)
                print("converted", f)
            else:
                print("missing, kept the current JSON:", f)

    data = {"topics": load("graph1_topics.json"), "memory": load("graph3_memory.json"),
            "pca": load("lou_pca.json"), "events": load("lou_events.json"),
            "agriculture": load("lou_agriculture.json")}
    DOCS.mkdir(exist_ok=True)
    out = DOCS / "data.js"
    out.write_text("// generated by topics/17_build_site.py - do not edit by hand\nwindow.SITE_DATA = "
                   + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB)")
    for k in ("pca", "events", "agriculture"):
        print(f"  {k}: {data[k]['source']}")


if __name__ == "__main__":
    main()
