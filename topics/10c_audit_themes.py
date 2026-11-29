# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 10c - precision audit of the team-dictionary themes.

    python topics/10c_audit_themes.py            # writes the sheet to fill (10 speeches per theme x language)
    python topics/10c_audit_themes.py --score    # reads the filled sheet, precision + 95 % CI per theme x language

Sheet: topics/data/theme_audit.xlsx, column 'pertinent' = 1 if the speech is really about the theme, else 0.
Contest-data derivative: stays in topics/data/ (git-ignored), share only inside the team.
"""
from __future__ import annotations

import argparse
import importlib.util
import re

import pandas as pd
from scipy.stats import beta

from common import DATA, LANG, ROOT

spec = importlib.util.spec_from_file_location("themes", ROOT / "10_themes.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
N_PER = 10
SHEET = DATA / "theme_audit.xlsx"


def make() -> None:
    dic = T.load_dict()
    th = pd.read_csv(DATA / "corpus_themes.csv")
    txt = pd.read_csv(DATA / "corpus.csv", usecols=["id", "clean_text"]).set_index("id")["clean_text"]
    th["lang"] = th["source"].map(LANG)
    rows = []
    for code, terms in dic.items():
        key = "th_" + code.split(" ")[0]
        for lang in ("fr", "en"):
            pool = th[th[key] & (th["lang"] == lang)]
            if pool.empty:
                continue
            g = T.compile_theme(terms[lang])
            pats = [p for pair in g.values() for p in pair if p is not None]
            for _, r in pool.sample(min(N_PER, len(pool)), random_state=7).iterrows():
                t = str(txt.loc[r["id"]]).replace("’", "'")
                hits = sorted({m.group(0).lower() for p in pats for m in p.finditer(t)})
                # excerpt centred on the first hit
                first = min((m.start() for p in pats for m in p.finditer(t)), default=0)
                a = max(0, first - 400)
                rows.append({"id": r["id"], "source": r["source"], "langue": lang, "theme": code.split(" ", 1)[1],
                             "termes_trouves": ", ".join(hits), "extrait": t[a:a + 1200], "pertinent": None})
    sheet = pd.DataFrame(rows).sample(frac=1, random_state=1)
    sheet.to_excel(SHEET, index=False)
    print(f"{len(sheet)} speeches to annotate -> {SHEET}")


def score() -> None:
    s = pd.read_excel(SHEET).dropna(subset=["pertinent"])
    s["pertinent"] = s["pertinent"].clip(0, 1)
    rows = []
    for (t, l), g in s.groupby(["theme", "langue"]):
        k, n = int(g["pertinent"].sum()), len(g)
        lo = beta.ppf(.025, k, n - k + 1) if k else 0.0
        hi = beta.ppf(.975, k + 1, n - k) if k < n else 1.0
        rows.append({"theme": t, "langue": l, "n": n, "precision": k / n, "ci_low": lo, "ci_high": hi})
    r = pd.DataFrame(rows)
    r.to_csv(DATA / "theme_audit_precision.csv", index=False)
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    score() if ap.parse_args().score else make()
