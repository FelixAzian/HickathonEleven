# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 5b - read the manual Google Trends exports (topics/external/trends_<CC>_<n>.csv).

    python topics/05_load_trends.py

Columns are mapped to study topics from their header (FR or EN). Output:
topics/external/trends_monthly.csv (topic, country, month, trends)
"""
from __future__ import annotations

import glob
import unicodedata
from pathlib import Path

import pandas as pd

from common import EXTERNAL

MAP = {  # header keyword (accent-free, lower case) -> topic ids
    "immigration": ["immigration"], "climat": ["climat"], "climate": ["climat"],
    "union europeenne": ["europe"], "european union": ["europe"],
    "sante": ["sante"], "health": ["sante"],
    "terroris": ["securite_terror"], "criminalit": ["securite_crime"], "crime": ["securite_crime"],
    "econom": ["economie_eco"], "chomage": ["economie_unemp"], "unemployment": ["economie_unemp"],
    "inflation": ["economie_infl"], "salaire minimum": ["economie_minwage"], "minimum wage": ["economie_minwage"],
    # generative AI before the generic term: it is the dedicated ChatGPT-shock series
    "ia generative": ["ai_generative"], "generative ai": ["ai_generative"], "generative artificial": ["ai_generative"],
    "intelligence artificielle": ["ia_numerique", "ai_strict"], "artificial intelligence": ["ia_numerique", "ai_strict"],
}
# topics measured by several Trends series: each series is z-scored, then averaged
COMPOSITE = {"securite": "securite_", "economie": "economie_"}


def norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def read_one(path: str) -> pd.DataFrame:
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, l in enumerate(lines) if l[:4].isdigit()) - 1
    t = pd.read_csv(path, skiprows=start)
    t = t.rename(columns={t.columns[0]: "month"})
    t["month"] = pd.to_datetime(t["month"]).dt.to_period("M").dt.to_timestamp()
    cc = Path(path).stem.split("_")[1].upper()
    rows = []
    for col in t.columns[1:]:
        topics = next((v for k, v in MAP.items() if k in norm(col)), None)
        if topics is None:
            print(f"  ! unmapped column {col!r} in {path}")
            continue
        val = pd.to_numeric(t[col].astype(str).str.replace(r"<\s*1", "0.5", regex=True), errors="coerce")
        for tp in topics:
            rows.append(pd.DataFrame({"topic": tp, "country": cc, "month": t["month"], "trends": val,
                                      "resolution": val.nunique(), "file": Path(path).name}))
    return pd.concat(rows)


def keep_best(d: pd.DataFrame) -> pd.DataFrame:
    """A series may appear in several exports (a joint export crushes small topics to 0-1):
    keep, per topic x country, the version with the most distinct values; flag low resolution."""
    best = d.groupby(["topic", "country", "file"])["resolution"].first().reset_index()
    best = best.sort_values("resolution", ascending=False).drop_duplicates(["topic", "country"])
    for r in best.itertuples():
        flag = "  <-- LOW RESOLUTION, re-export this topic alone" if r.resolution < 15 else ""
        print(f"  {r.country} {r.topic:18s} from {r.file:28s} distinct values = {r.resolution}{flag}")
    return d.merge(best[["topic", "country", "file"]], on=["topic", "country", "file"])


def main() -> None:
    files = sorted(glob.glob(str(EXTERNAL / "trends_*_*.csv")))
    if not files:
        raise SystemExit("no trends_<CC>_<n>.csv files in topics/external/ (see external/README.md)")
    d = keep_best(pd.concat([read_one(f) for f in files])).drop(columns=["resolution", "file"])
    for name, prefix in COMPOSITE.items():
        sub = d[d.topic.str.startswith(prefix)].copy()
        if sub.empty:
            continue
        print(f"  {name}: combining {sorted(sub.topic.unique())}")
        sub["trends"] = sub.groupby(["topic", "country"])["trends"].transform(lambda s: (s - s.mean()) / s.std())
        sub = sub.groupby(["country", "month"], as_index=False)["trends"].mean().assign(topic=name)
        d = pd.concat([d[~d.topic.str.startswith(prefix)], sub])
    d.to_csv(EXTERNAL / "trends_monthly.csv", index=False)
    print(d.groupby(["topic", "country"])["trends"].agg(["count", "mean", "max"]).round(1).to_string())


if __name__ == "__main__":
    main()
