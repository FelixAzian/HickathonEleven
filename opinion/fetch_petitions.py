# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Download UK Parliament petitions through the official, free JSON API.

    python opinion/fetch_petitions.py [--parliaments 1 2 3] [--pause 1.0]

Only non-identifying fields are kept (no creator name or any other personal data,
cf. contest rules art. 7 bis iii). Pages are cached in opinion/data/petition_pages/ so the
script can be interrupted and resumed. Output: opinion/data/petitions_uk.csv
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd
import requests

from common import DATA

API = "https://petition.parliament.uk/archived/petitions.json"
KEEP = ["action", "background", "additional_details", "state",
        "opened_at", "created_at", "closed_at", "signature_count",
        "response_threshold_reached_at", "debate_threshold_reached_at"]
HEADERS = {"User-Agent": "research-script (hackathon pilot study)"}


def fetch_page(session: requests.Session, parliament: int, page: int, cache_dir) -> dict:
    path = cache_dir / f"p{parliament}_{page:05d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    for attempt in range(5):
        r = session.get(API, params={"parliament": parliament, "page": page},
                        headers=HEADERS, timeout=30)
        if r.status_code == 200:
            data = r.json()
            # strip everything except whitelisted attributes before caching
            slim = {"links": data.get("links", {}),
                    "parliament": (data["data"][0].get("parliament", {}) if data.get("data") else {}),
                    "data": [{"id": d["id"], **{k: d["attributes"].get(k) for k in KEEP}}
                             for d in data.get("data", [])]}
            path.write_text(json.dumps(slim), encoding="utf-8")
            return slim
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed: parliament={parliament} page={page} ({r.status_code})")


def main() -> None:
    ap = argparse.ArgumentParser()
    # API numbering: 1 = 2015-2017, 3 = 2017-2019 (2 = 2010-2015, 4 = 2019-2024)
    ap.add_argument("--parliaments", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--from-cache", action="store_true",
                    help="only assemble the CSV from pages already downloaded (no request)")
    ap.add_argument("--out", default=str(DATA / "petitions_uk.csv"))
    args = ap.parse_args()
    cache = DATA / "petition_pages"
    cache.mkdir(exist_ok=True)
    rows = []
    if args.from_cache:
        for f in sorted(cache.glob("p*_*.json")):
            p = int(f.stem[1:].split("_")[0])
            rows += [{**r, "parliament": p} for r in json.loads(f.read_text(encoding="utf-8"))["data"]]
        write(rows, args.out)
        return
    s = requests.Session()
    for p in args.parliaments:
        first = fetch_page(s, p, 1, cache)
        last = first["links"].get("last") or ""
        n_pages = int(last.split("page=")[1].split("&")[0]) if "page=" in last else 1
        print(f"parliament {p}: {first['parliament'].get('period')} -> {n_pages} pages", flush=True)
        for page in range(1, n_pages + 1):
            cached = (cache / f"p{p}_{page:05d}.json").exists()
            d = fetch_page(s, p, page, cache)
            for row in d["data"]:
                rows.append({**row, "parliament": p})
            if not cached:
                time.sleep(args.pause)
            if page % 100 == 0:
                print(f"  {page}/{n_pages}", flush=True)
    write(rows, args.out)


def write(rows: list[dict], out: str) -> None:
    df = pd.DataFrame(rows).drop_duplicates("id")
    df["opened_at"] = pd.to_datetime(df["opened_at"], errors="coerce", utc=True)
    df.to_csv(out, index=False)
    print(len(df), "petitions ->", out)
    print(df["state"].value_counts())
    print(df.set_index("opened_at").resample("QE").size())


if __name__ == "__main__":
    main()
