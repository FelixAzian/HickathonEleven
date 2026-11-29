# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Step 10d - Lou's final Anger Score V3 applied to our cleaned corpus, with her frozen model.

    python topics/10d_tension_v3.py [--model results/aligned_pca/aligned_models.joblib]

Exact application from Lou's README (scripts/README.md, section 3.5): base scaler on the 6 V1 features,
median imputation + reference standardisation of the 126 extra features, projection on the
'scores_0.95' weights, standardised with the reference mean / std. Nothing is re-fitted.
The .joblib comes from a teammate (trusted source); it is not committed.
Output: topics/data/tension.csv gains a column tension_v3; data/check_10d.txt
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from common import DATA, REPO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(REPO / "results" / "aligned_pca" / "aligned_models.joblib"))
    m = joblib.load(ap.parse_args().model)
    base = m["base_model"]
    b, new = list(base["features"]), list(m["new_features"])
    fit = m["models"]["scores_0.95"]
    ids = set(pd.read_csv(DATA / "corpus.csv", usecols=["id"])["id"])
    parts = []
    for f in ("x_train_final.csv", "x_test_final.csv"):
        for ch in pd.read_csv(REPO / "data" / f, usecols=["id", *b, *new], chunksize=200_000):
            ch = ch[ch["id"].isin(ids)]
            xb = base["scaler"].transform(ch[b])
            xn = ((ch[new].fillna(m["median"]) - m["mean"]) / m["std"]).to_numpy()
            X = np.column_stack([xb, xn])
            parts.append(pd.DataFrame({"id": ch["id"].to_numpy(),
                                       "tension_v3": (X @ fit["weights"] - fit["mean"]) / fit["std"]}))
    v3 = pd.concat(parts).drop_duplicates("id")
    t = pd.read_csv(DATA / "tension.csv").drop(columns=["tension_v3"], errors="ignore").merge(v3, on="id", how="left")
    t.to_csv(DATA / "tension.csv", index=False)
    lines = [f"V3 scored: {t['tension_v3'].notna().sum():,} / {len(t):,}",
             f"corr V3 vs V1 (our recomputation): {t[['tension_v3', 'tension_cpca']].corr().iloc[0, 1]:.3f}",
             f"V3 mean {t['tension_v3'].mean():+.3f}, sd {t['tension_v3'].std():.3f}"]
    (DATA / "check_10d.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
