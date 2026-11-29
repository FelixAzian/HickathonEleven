# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 2 gate - precision of the keyword topic assignment, from the manual audit.

    python topics/02b_audit_precision.py

Input: topics/data/topic_audit.xlsx (column 'pertinent (1/0)' filled by hand)
Gate (pre-registered): precision >= 80 % per topic x language.
Output: topics/data/check_02b.txt
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import beta

from common import DATA


def main() -> None:
    a = pd.read_excel(DATA / "topic_audit.xlsx")
    col = "pertinent (1/0)"
    a[col] = pd.to_numeric(a[col], errors="coerce")
    done = a.dropna(subset=[col])
    g = done.groupby(["topic", "lang"])[col].agg(["sum", "count"])
    g["precision"] = g["sum"] / g["count"]
    # exact (Clopper-Pearson) 95 % CI: 25 items is a small sample
    g["ci_low"] = [beta.ppf(.025, k, n - k + 1) if k > 0 else 0 for k, n in zip(g["sum"], g["count"])]
    g["ci_high"] = [beta.ppf(.975, k + 1, n - k) if k < n else 1 for k, n in zip(g["sum"], g["count"])]
    g["gate_80"] = g["precision"].ge(0.8).map({True: "PASS", False: "FAIL"})
    lines = [f"annotated rows: {len(done)} / {len(a)}", "", g.round(2).to_string(), "",
             "overall precision per topic:", done.groupby("topic")[col].mean().round(2).to_string()]
    extra = [c for c in a.columns if c not in {"priorite", "topic", "lang", "source", "date", "clean_text", col, "id"}]
    if extra:
        lines += ["", f"annotator notes columns: {extra}"]
    (DATA / "check_02b.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
