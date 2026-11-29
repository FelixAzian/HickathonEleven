# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 5a - press attention and tone per topic x country, GDELT DOC 2.0 API (free, official).

    python topics/05_fetch_gdelt.py              # timelines (volume + tone), 2017-2024
    python topics/05_fetch_gdelt.py --artlist    # 10 sample titles per query, for the precision check

GDELT searches the English machine translation of non-English sources, so one English query per
topic is used for all countries (comparable queries). Raw responses cached in topics/external/gdelt/.
Rate limit: the API asks for <= 1 request / 5 s; we wait 8 s and back off on refusal.
Output: topics/external/gdelt_monthly.csv (topic, country, month, attention, tone)
"""
from __future__ import annotations

import argparse
import io
import time

import pandas as pd
import requests

from common import EXTERNAL

API = "https://api.gdeltproject.org/api/v2/doc/doc"
QUERIES = {
    "immigration": '(immigration OR migrants OR asylum OR refugees)',
    "climat": '("climate change" OR "global warming" OR "greenhouse gas" OR "carbon emissions")',
    "europe": '("european union" OR brexit OR "european commission" OR eurozone)',
    "sante": '(covid OR pandemic OR hospitals OR "public health" OR vaccine)',
    "securite": '(terrorism OR terrorist OR crime OR police)',
    "economie": '(unemployment OR inflation OR recession OR "economic growth")',
    "ia_numerique": '("artificial intelligence" OR chatgpt OR algorithm OR "social media")',
    "ai_strict": '("artificial intelligence" OR chatgpt OR "generative ai")',
}
COUNTRIES = {"FR": "france", "UK": "unitedkingdom", "US": "unitedstates"}
CACHE = EXTERNAL / "gdelt"
CACHE.mkdir(exist_ok=True)


def call(params: dict, path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    for attempt in range(25):
        time.sleep(45 if attempt else 10)
        try:
            r = requests.get(API, params=params, timeout=120,
                             headers={"User-Agent": "research-script (hackathon study)"})
        except requests.RequestException as e:
            print("   network error:", e, flush=True)
            continue
        txt = r.text.lstrip("﻿")
        if r.status_code == 200 and not txt.startswith("Please limit") and len(txt) > 20:
            path.write_text(txt, encoding="utf-8")
            return txt
        print(f"   refused/empty (attempt {attempt + 1}): {txt[:60]!r}", flush=True)
    raise RuntimeError(f"failed: {params}")


def timelines() -> None:
    """Priority 1: attention = 'Volume Intensity' per source country (1 call per topic, % of that
    country's monitored coverage). Priority 2: tone per country for the panel topics."""
    att = []
    for topic, q in QUERIES.items():
        params = {"query": q, "mode": "timelinesourcecountry", "format": "csv",
                  "startdatetime": "20170101000000", "enddatetime": "20241231235959"}
        try:
            d = pd.read_csv(io.StringIO(call(params, CACHE / f"{topic}_sourcecountry.csv")))
        except RuntimeError as e:
            print(f"{topic:12s} attention SKIPPED ({e})", flush=True)
            continue
        d.columns = ["date", "series", "value"]
        for cc, name in {"FR": "France", "UK": "United Kingdom", "US": "United States"}.items():
            x = d[d["series"] == f"{name} Volume Intensity"].copy()
            x["date"] = pd.to_datetime(x["date"])
            m = x.set_index("date")["value"].resample("MS").mean().rename("attention").reset_index()
            att.append(m.rename(columns={"date": "month"}).assign(topic=topic, country=cc))
        print(f"{topic:12s} attention ok", flush=True)
    att = pd.concat(att)
    att.to_csv(EXTERNAL / "gdelt_monthly.csv", index=False)  # usable before tone is complete
    tones = []
    for topic in ["climat", "europe", "sante", "securite", "economie", "immigration", "ai_strict"]:
        for cc, name in COUNTRIES.items():
            params = {"query": f"{QUERIES[topic]} sourcecountry:{name}", "mode": "timelinetone", "format": "csv",
                      "startdatetime": "20170101000000", "enddatetime": "20241231235959"}
            try:
                d = pd.read_csv(io.StringIO(call(params, CACHE / f"{topic}_{cc}_timelinetone.csv")))
            except RuntimeError as e:
                print("   skipped:", e, flush=True)
                continue
            d.columns = ["date", "series", "tone"]
            d["date"] = pd.to_datetime(d["date"])
            m = d.set_index("date")["tone"].resample("MS").mean().reset_index().rename(columns={"date": "month"})
            tones.append(m.assign(topic=topic, country=cc))
            print(f"{topic:12s} {cc} tone ok", flush=True)
            out = att.merge(pd.concat(tones), on=["topic", "country", "month"], how="left")
            out.to_csv(EXTERNAL / "gdelt_monthly.csv", index=False)  # rewritten after each success
    print(out.groupby(["topic", "country"])[["attention", "tone"]].count().unstack().to_string())


def artlist() -> None:
    rows = []
    for topic, q in QUERIES.items():
        for cc, name in COUNTRIES.items():
            params = {"query": f"{q} sourcecountry:{name}", "mode": "artlist", "format": "csv",
                      "maxrecords": 10, "sort": "hybridrel",
                      "startdatetime": "20230101000000", "enddatetime": "20241231235959"}
            txt = call(params, CACHE / f"artlist_{topic}_{cc}.csv")
            d = pd.read_csv(io.StringIO(txt))
            d.insert(0, "country", cc)
            d.insert(0, "topic", topic)
            rows.append(d)
    out = pd.concat(rows)
    out["relevant (1/0)"] = ""
    out.to_csv(EXTERNAL / "gdelt_precision_audit.csv", index=False)
    print(f"{len(out)} titles -> topics/external/gdelt_precision_audit.csv (column 'relevant' to fill)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artlist", action="store_true")
    a = ap.parse_args()
    artlist() if a.artlist else timelines()
