# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Shared constants and helpers for the UK pilot study (parliament vs citizens)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = ROOT / "data"          # derived files (git-ignored: contain contest data derivatives)
EXTERNAL = ROOT / "external"  # public external resources (NRC lexicon, EmoBank, Trends CSVs)
FIGS = ROOT / "figures"
for d in (DATA, EXTERNAL, FIGS):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "eda"))
from eda_explore import PROCEDURAL, read_sampled_csv  # noqa: E402,F401

START, END = "2015-06-01", "2019-12-31"

BREXIT = re.compile(
    r"brexit|\bEU\b|european union|article 50|referendum|withdrawal agreement|"
    r"backstop|no[- ]deal|leave the eu|remain in the eu|single market|customs union", re.I)

EVENTS = {
    "2016-06-23": "Référendum Brexit",
    "2017-03-29": "Article 50",
    "2017-06-08": "Élections 2017",
    "2019-01-15": "Rejet accord (meaningful vote)",
    "2019-03-29": "Date de sortie initiale",
    "2019-07-24": "Johnson PM",
    "2019-12-12": "Élections 2019",
}
