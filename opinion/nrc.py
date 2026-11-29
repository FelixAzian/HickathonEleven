# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""The measurement instrument: NRC VAD lexicon scores (Mohammad, 2018), identical code for
speeches and citizen texts.

    python opinion/nrc.py      # sanity check against the precomputed contest features

Definitions follow the contest feature dictionary:
    V_mean / A_mean       mean score of NRC-matched words (0.5 if no match)
    high_arousal_frac     share of matched words with arousal > 0.6
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from pathlib import Path

# paths relative to this file (nrc.py is also imported from topics/, which has its own `common`)
_HERE = Path(__file__).resolve().parent
EXTERNAL, DATA = _HERE / "external", _HERE / "data"

# NRC VAD v2.1 (2025), native scale [-1, 1], mapped to [0, 1] with (x + 1) / 2: this
# reproduces the contest features (r = .94 for V, .90 for A on UK speeches), v1 only .78.
LEXICON = EXTERNAL / "nrc21" / "NRC-VAD-Lexicon-v2.1" / "NRC-VAD-Lexicon-v2.1.txt"
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def load_lexicon() -> dict[str, tuple[float, float]]:
    lex = pd.read_csv(LEXICON, sep="\t", header=0, keep_default_na=False, quoting=3)
    lex.columns = ["w", "V", "A", "D"]
    lex = lex[~lex["w"].str.contains(" ")]  # single words only (multi-word expressions ignored)
    return {w: ((v + 1) / 2, (a + 1) / 2) for w, v, a in zip(lex["w"], lex["V"], lex["A"])}


_LEX = None


def score(text: str, exclude: re.Pattern | None = None) -> tuple[float, float, float, float, int]:
    """V_mean, A_mean, high-arousal share, V_abs_neutral (mean |V - .5| per word), n_hits.
    `exclude`: optional regex of words to ignore (e.g. a topic's own keywords)."""
    global _LEX
    if _LEX is None:
        _LEX = load_lexicon()
    toks = TOKEN.findall(str(text).lower())
    if exclude is not None:
        toks = [t for t in toks if not exclude.fullmatch(t)]
    hits = [_LEX[t] for t in toks if t in _LEX]
    if not hits:
        return 0.5, 0.5, 0.0, 0.0, 0
    arr = np.asarray(hits)
    return (arr[:, 0].mean(), arr[:, 1].mean(), (arr[:, 1] > 0.6).mean(),
            np.abs(arr[:, 0] - 0.5).mean(), len(hits))


def score_frame(texts: pd.Series, exclude: re.Pattern | None = None) -> pd.DataFrame:
    return pd.DataFrame([score(t, exclude) for t in texts],
                        columns=["V", "A", "high_arousal_frac", "V_abs_neutral", "n_hits"], index=texts.index)


def main() -> None:
    sp = pd.read_csv(DATA / "speeches_uk.csv", nrows=20000)
    s = score_frame(sp["clean_text"])
    for mine, ref in [("V", "nrc_V_mean"), ("A", "nrc_A_mean"),
                      ("high_arousal_frac", "ctx_high_arousal_fraction")]:
        r = np.corrcoef(s[mine], sp[ref])[0, 1]
        print(f"{mine:>18} vs {ref:<26} r = {r:.3f}   mean diff = {(s[mine] - sp[ref]).mean():+.4f}")


if __name__ == "__main__":
    main()
