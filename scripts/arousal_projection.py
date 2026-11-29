"""Projette les discours sur des exemples annotés avec les features du concours."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import re

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parents[1] / "data"
TARGET = "arousal_chunks_weighted_mean"
RIDGE = 0.15


def family(col):
    for prefix, name in [("nrc_", "NRC"), ("glove_", "GloVe"), ("native_", "rhétorique native"),
                         ("en_", "rhétorique anglaise"), ("ctx_", "contexte NRC")]:
        if col.startswith(prefix):
            return name
    return "structure"


def kernel(x, anchors, bandwidth):
    # Familles déjà ramenées à un poids égal en distance. La partie linéaire
    # apprend les directions utiles, la gaussienne tient compte du voisinage.
    distances = euclidean_distances(x, anchors, squared=True)
    return (x @ anchors.T + np.exp(-distances / bandwidth)) / 2


def fit(anchors, y):
    width = max(float(np.median(pdist(anchors, "sqeuclidean"))), 1e-6)
    gram = kernel(anchors, anchors, width)
    # Intercept libre dans la régression ridge à noyau.
    system = np.block([[gram + RIDGE * np.eye(len(y)), np.ones((len(y), 1))],
                       [np.ones((1, len(y))), np.zeros((1, 1))]])
    coefficients = np.linalg.solve(system, np.append(y, 0))
    return width, coefficients


def predict(x, anchors, fitted):
    width, coefficients = fitted
    return np.clip(kernel(x, anchors, width) @ coefficients[:-1] + coefficients[-1], 0, 1)


def concordance(a, b):
    return 2 * np.mean((a - a.mean()) * (b - b.mean())) / (
        a.var() + b.var() + (a.mean() - b.mean()) ** 2)


def text_groups(texts):
    # Garder dans un même pli les copies et les variantes proches de formules.
    sets = [set(re.findall(r"[^\W\d_]+", t.casefold())) for t in texts]
    groups = np.arange(len(sets))
    for i, first in enumerate(sets):
        for j, second in enumerate(sets[:i]):
            if len(first & second) >= 0.8 * max(1, len(first | second)):
                groups[groups == groups[j]] = groups[i]
    return groups


def main():
    train_file = DATA / "x_train_final.csv"
    test_file = DATA / "x_test_final.csv"
    labels = pd.read_csv(DATA / "projection_notes_luna.csv", dtype={"id": str}).set_index("id")
    passages = pd.read_csv(DATA / "projection_passages.csv", dtype={"id": str}).set_index("id")
    assert len(labels) == 96 and labels.index.is_unique and set(labels.index) == set(passages.index)
    assert labels.arousal.between(0, 1).all()
    cols = [c for c in pd.read_csv(train_file, nrows=0) if c not in {"id", "source", "date", "clean_text"}]
    test_cols = pd.read_csv(test_file, nrows=0).columns
    assert set(cols).issubset(test_cols)
    fam = np.array([family(c) for c in cols])
    blocks = list(dict.fromkeys(fam))
    # L'échantillon de mise à l'échelle provient uniquement du train.
    scale_sample, rows = [], []
    rng = np.random.default_rng(2026)
    for batch in pd.read_csv(train_file, usecols=["id", "source", *cols], dtype={"id": str}, chunksize=20000):
        scale_sample.append(batch.loc[rng.random(len(batch)) < 0.015, cols])
        rows.append(batch.loc[batch.id.isin(labels.index)])
    anchors = pd.concat(rows).set_index("id").loc[labels.index]
    sample = pd.concat(scale_sample)
    medians = sample.median().fillna(0)
    scaler = StandardScaler().fit(sample.fillna(medians))
    block_scale = np.array([np.sqrt((fam == f).sum() * len(blocks)) for f in fam])

    def transform(frame):
        return np.clip(scaler.transform(frame[cols].fillna(medians)), -4, 4) / block_scale

    x = transform(anchors)
    y = labels.arousal.to_numpy()
    groups = text_groups(passages.loc[labels.index, "clean_text"])
    folds = list(StratifiedGroupKFold(4, shuffle=True, random_state=32).split(x, anchors.source, groups))
    results = {"NRC": anchors.nrc_A_mean.to_numpy()}
    for omit in [None, *blocks]:
        part = x if omit is None else x[:, fam != omit]
        preds = np.empty(len(y))
        for train, valid in folds:
            preds[valid] = predict(part[valid], part[train], fit(part[train], y[train]))
        results["projection" if omit is None else f"sans {omit}"] = preds
    audit = pd.DataFrame({"source": anchors.source, "luna": y, **results}, index=labels.index)
    audit.to_csv(DATA / "projection_validation.csv")
    for name, preds in results.items():
        print(name, "CCC", round(concordance(y, preds), 3), "MAE", round(np.abs(y - preds).mean(), 3))
    print("features", {b: int((fam == b).sum()) for b in blocks})
    final = fit(x, y)
    output = DATA / "submission_arousal_projection.csv"
    with NamedTemporaryFile(dir=DATA, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        first = True
        for batch in pd.read_csv(test_file, usecols=["id", *cols], dtype={"id": str}, chunksize=16000):
            submission = pd.DataFrame({"id": batch.id, "valence_chunks_weighted_mean": batch.nrc_V_mean,
                                       TARGET: predict(transform(batch), x, final)})
            submission.to_csv(staging, mode="a", header=first, index=False)
            first = False
        check = pd.read_csv(staging, dtype={"id": str})
        template = pd.read_csv(DATA / "y_test_zero.csv", dtype={"id": str})
        assert check.columns.equals(template.columns) and check.id.equals(template.id) and check.id.is_unique
        assert check.iloc[:, 1:].apply(lambda s: s.between(0, 1).all()).all()
        staging.replace(output)
        print(len(check), "discours", output.name)
    finally:
        staging.unlink(missing_ok=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
