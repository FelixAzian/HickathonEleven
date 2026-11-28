# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Score speeches and petitions with the same instrument and aggregate them into time series.

    python opinion/build_series.py [--min-n 10]

Inputs : opinion/data/speeches_uk.csv (prep_speeches.py), opinion/data/petitions_uk.csv
         (fetch_petitions.py), optional opinion/external/trends_*.csv (manual Google Trends
         exports, weekly, United Kingdom).
Outputs: opinion/data/series_weekly.csv, opinion/data/series_monthly.csv
Columns: {parl,cit}_{all,brexit}_{V,A,haf,n}, cit_{all,brexit}_logsig, cit_debate_n, trends_*
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from common import BREXIT, DATA, END, EXTERNAL, START
from nrc import score_frame

FREQS = {"weekly": "W-SUN", "monthly": "MS"}


def scored(name: str, df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    cache = DATA / f"{name}_scored_{len(df)}.csv"
    if cache.exists():
        return df.join(pd.read_csv(cache, index_col=0))
    s = score_frame(df[text_col])
    s.to_csv(cache)
    return df.join(s)


def load_speeches() -> pd.DataFrame:
    sp = pd.read_csv(DATA / "speeches_uk.csv")
    sp = sp[~sp["procedural"] & (sp["n_words"] >= 20)].reset_index(drop=True)
    sp = scored("speeches", sp, "clean_text")
    sp["date"] = pd.to_datetime(sp["date"])
    sp["brexit"] = sp["clean_text"].astype(str).str.contains(BREXIT)
    return sp


def load_petitions(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"{path} not found -> citizen text series skipped")
        return None
    pe = pd.read_csv(path)
    pe = pe[~pe["state"].isin(["rejected", "hidden"])].reset_index(drop=True)
    pe["text"] = (pe["action"].fillna("") + ". " + pe["background"].fillna("") + " "
                  + pe["additional_details"].fillna(""))
    pe = scored("petitions", pe, "text")
    pe["date"] = pd.to_datetime(pe["opened_at"], utc=True).dt.tz_localize(None)
    pe["brexit"] = pe["text"].str.contains(BREXIT)
    pe["logsig"] = np.log1p(pe["signature_count"].fillna(0))
    return pe


def aggregate(df: pd.DataFrame, prefix: str, freq: str, min_n: int, extra: bool) -> pd.DataFrame:
    df = df[(df["date"] >= START) & (df["date"] <= END)]
    out = {}
    for topic, sub in [("all", df), ("brexit", df[df["brexit"]])]:
        g = sub.set_index("date").resample(freq)
        agg = g.agg({"V": "mean", "A": "mean", "high_arousal_frac": "mean"})
        n = g.size()
        agg.loc[n < min_n, :] = np.nan
        out[f"{prefix}_{topic}_V"] = agg["V"]
        out[f"{prefix}_{topic}_A"] = agg["A"]
        out[f"{prefix}_{topic}_haf"] = agg["high_arousal_frac"]
        out[f"{prefix}_{topic}_n"] = n
        if extra:
            out[f"{prefix}_{topic}_logsig"] = g["logsig"].mean().where(n >= min_n)
    return pd.DataFrame(out)


def load_trends(freq: str) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(EXTERNAL / "trends_*.csv"))):
        lines = Path(f).read_text(encoding="utf-8-sig").splitlines()
        start = next(i for i, l in enumerate(lines) if l[:4].isdigit()) - 1  # header row
        t = pd.read_csv(f, skiprows=start)
        t.columns = ["date", "value"] + list(t.columns[2:])
        # Trends weeks are labelled by their first day (Sunday): move to the week's last day
        t["date"] = pd.to_datetime(t["date"]) + pd.Timedelta(days=6)
        t["value"] = pd.to_numeric(t["value"].astype(str).str.replace(r"<\s*1", "0.5", regex=True),
                                   errors="coerce")
        name = "trends_" + Path(f).stem.removeprefix("trends_")
        frames.append(t.set_index("date")["value"].resample(freq).mean().rename(name))
    return pd.concat(frames, axis=1) if frames else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--petitions", default=str(DATA / "petitions_uk.csv"))
    args = ap.parse_args()
    sp = load_speeches()
    pe = load_petitions(Path(args.petitions))
    for name, freq in FREQS.items():
        parts = [aggregate(sp, "parl", freq, args.min_n, extra=False)]
        if pe is not None:
            parts.append(aggregate(pe, "cit", freq, args.min_n, extra=True))
            deb = pd.to_datetime(pe["debate_threshold_reached_at"], utc=True, errors="coerce")
            parts.append(deb.dt.tz_localize(None).dropna().to_frame("d").set_index("d")
                         .resample(freq).size().rename("cit_debate_n"))
        tr = load_trends(freq)
        if not tr.empty:
            parts.append(tr)
        s = pd.concat(parts, axis=1).loc[START:END]
        s.index.name = "date"
        s.to_csv(DATA / f"series_{name}.csv")
        print(f"\n{name}: {len(s)} periods")
        print(s.filter(like="_n").describe().round(1).to_string())


if __name__ == "__main__":
    main()
