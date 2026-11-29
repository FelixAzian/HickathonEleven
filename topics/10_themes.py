# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 10 - assign the 10 team themes (data/dictionnaire_thematiques_parlement*.csv) to speeches,
plus two non-lexical markers.

    python topics/10_themes.py

Rule: a theme is assigned when the speech has >= 2 term hits AND at least one hit is a
non-polysemous term (polysemous terms only count alongside an unambiguous one). Self-referential
words (Assemblée nationale, Sénat, Parliament, majority...) are treated as polysemous.
Also computed:
  - chahut (Assemblée only, the only transcript with stage directions): the speech carries
    "(Exclamations ...)", "(Protestations ...)", "(Huées)", "(Murmures)", "(Brouhaha)", "(Vives ...)";
    applause is kept separately.
Output: topics/data/corpus_themes.csv, topics/data/check_10.txt
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

# worker processes (Windows spawn) inherit a sys.path where opinion/ comes first: force topics/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, LANG, REPO  # noqa: E402

DICT_GLOB = "dictionnaire_thematiques_parlement*.csv"
SELF_REF = {"assemblée nationale", "sénat", "parlement", "majorité", "opposition", "ordre du jour",
            "national assembly", "senate", "parliament", "majority", "opposition", "agenda", "constitution"}
CHAHUT = r"\((?:[^()]{0,80}?)\b(?:Exclamations|Protestations|Huées|Murmures|Brouhaha|Vives?\s+\w+|Bruit|Claquements de pupitres)"
APPLAUSE = r"\((?:[^()]{0,40}?)\bApplaudissements"


def term_regex(term: str) -> tuple[str, bool]:
    t = term.strip()
    case = bool(re.fullmatch(r"[A-Z0-9.\-]{2,8}", t)) or t in {"IA", "AI"}
    p = re.escape(t).replace(r"\ ", r"\s+").replace("'", "['’]")
    if t[-1].isalpha() and not case:
        p += r"(?:s|x|es)?"
    return rf"(?<!\w){p}(?!\w)", case


def load_dict() -> dict:
    out = {}
    for f in sorted((REPO / "data").glob(DICT_GLOB)):
        try:
            d = pd.read_csv(f, skiprows=2, encoding="utf-8")
        except UnicodeDecodeError:
            d = pd.read_csv(f, skiprows=2, encoding="cp1252")
        code = f.stem.split(" - ")[-1]
        d = d.dropna(subset=["Terme (FR)"])
        terms = {"fr": [], "en": []}
        for _, r in d.iterrows():
            poly = str(r.get("Polysémique", "")).strip().lower() == "oui"
            for lang, col in (("fr", "Terme (FR)"), ("en", "English")):
                if pd.notna(r[col]):
                    w = str(r[col]).strip()
                    terms[lang].append((w, poly or w.lower() in SELF_REF))
        out[code] = terms
    return out


def compile_theme(terms):
    groups = {}
    for poly in (False, True):
        ci = [term_regex(t)[0] for t, p in terms if p == poly and not term_regex(t)[1]]
        cs = [term_regex(t)[0] for t, p in terms if p == poly and term_regex(t)[1]]
        groups[poly] = (re.compile("|".join(ci), re.I) if ci else None, re.compile("|".join(cs)) if cs else None)
    return groups


def count(texts: pd.Series, pats) -> pd.Series:
    n = pd.Series(0, index=texts.index)
    for p in pats:
        if p is not None:
            n += texts.str.count(p)
    return n


def work(args):
    """One chunk of speeches (same language): theme counts + stage directions."""
    texts, lang, is_an = args
    s = pd.Series(texts)
    dic = load_dict()
    res = {}
    for code, terms in dic.items():
        key = "th_" + code.split(" ")[0]
        g = compile_theme(terms[lang])
        np_, p_ = count(s, g[False]), count(s, g[True])
        res[f"n{key}"] = (np_ + p_).to_numpy()
        res[key] = ((np_ >= 1) & (np_ + p_ >= 2)).to_numpy()
    res["chahut"] = s.str.contains(CHAHUT, regex=True).to_numpy() & is_an
    res["applause"] = s.str.contains(APPLAUSE, regex=True).to_numpy() & is_an
    return res


def main() -> None:
    from multiprocessing import Pool
    import numpy as np
    dic = load_dict()
    names = {code: code.split(" ", 1)[1] for code in dic}
    d = pd.read_csv(DATA / "corpus.csv", parse_dates=["date"])
    d["lang"] = d["source"].map(LANG)
    d["clean_text"] = d["clean_text"].str.replace("’", "'", regex=False)
    d = d.sort_values("lang", kind="stable").reset_index(drop=True)
    jobs, idx = [], []
    for lang, g in d.groupby("lang"):
        for part in np.array_split(g.index.to_numpy(), 12):
            jobs.append((d.loc[part, "clean_text"].tolist(), lang, (d.loc[part, "source"] == "assemblee").to_numpy()))
            idx.append(part)
    out = d.drop(columns=["clean_text"]).copy()
    cols = {}
    print(f"milestone 0/{len(jobs)} chunks (corpus loaded, {len(d):,} speeches)", flush=True)
    with Pool(10) as pool:
        for k, (part, res) in enumerate(zip(idx, pool.imap(work, jobs)), 1):
            for c, v in res.items():
                cols.setdefault(c, np.zeros(len(d), dtype=v.dtype))[part] = v
            print(f"milestone {k}/{len(jobs)} chunks", flush=True)
    for c, v in cols.items():
        out[c] = v
    out.to_csv(DATA / "corpus_themes.csv", index=False)

    th = [c for c in out if c.startswith("th_")]
    share = out.groupby("source")[th].mean().T.round(3)
    share.index = [names[[k for k in dic if k.startswith(c[3:])][0]] for c in share.index]
    an = out["source"] == "assemblee"
    lines = ["theme share per parliament (>=2 hits incl. >=1 unambiguous):", share.to_string(), "",
             f"chahut rate AN: {out.loc[an, 'chahut'].mean():.4f}; applause {out.loc[an, 'applause'].mean():.4f}",
             "speeches with no theme:\n" + (~out[th].any(axis=1)).groupby(out["source"]).mean().round(3).to_string()]
    (DATA / "check_10.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
