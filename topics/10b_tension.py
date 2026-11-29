# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 10b - Lou's political tension score applied to our cleaned corpus.

    python topics/10b_tension.py

Uses Lou's own code (branch origin/lou, scripts/score.py): same 6 features, same sign constraints,
same constrained PCA, same reference population (70 % oldest speeches) and standardisation.
Two scores: the fixed-weight composite and the constrained-PCA score.
Output: topics/data/tension.csv (id, tension_composite, tension_cpca), data/check_10b.txt
"""
from __future__ import annotations

import importlib.util
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, REPO


def lou_module():
    src = subprocess.run(["git", "show", "origin/lou:scripts/score.py"], cwd=REPO, capture_output=True,
                         text=True, encoding="utf-8", check=True).stdout
    f = Path(tempfile.gettempdir()) / "lou_score.py"
    f.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("lou_score", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> None:
    L = lou_module()
    ids = pd.read_csv(DATA / "corpus.csv", usecols=["id", "date"], parse_dates=["date"])
    parts = []
    for f in ("x_train_final.csv", "x_test_final.csv"):
        x = pd.read_csv(REPO / "data" / f, usecols=["id", *L.FEATURES])
        parts.append(x[x["id"].isin(ids["id"])])
    x = ids.merge(pd.concat(parts).drop_duplicates("id"), on="id", how="left")
    ok = x[L.FEATURES].notna().all(axis=1)
    x = x[ok].reset_index(drop=True)
    ref = x["date"] < x["date"].quantile(0.7)
    mu, sd = x.loc[ref, L.FEATURES].mean(), x.loc[ref, L.FEATURES].std(ddof=0)
    X = ((x[L.FEATURES] - mu) / sd).to_numpy()
    comp = X @ L.COMPOSITE_WEIGHTS
    w, var = L.constrained_pca(X[ref.to_numpy()])[:2]
    cp = X @ w
    out = pd.DataFrame({"id": x["id"]})
    for name, s in (("tension_composite", comp), ("tension_cpca", cp)):
        out[name] = (s - s[ref.to_numpy()].mean()) / s[ref.to_numpy()].std()
    out.to_csv(DATA / "tension.csv", index=False)
    lines = [f"speeches scored: {len(out):,} (missing features: {(~ok).sum():,})",
             "constrained PCA weights: " + ", ".join(f"{f}={v:+.3f}" for f, v in zip(L.FEATURES, w)),
             f"corr composite vs cpca: {np.corrcoef(comp, cp)[0, 1]:.3f}"]
    (DATA / "check_10b.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
