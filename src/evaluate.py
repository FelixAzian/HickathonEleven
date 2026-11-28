# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# SPDX-License-Identifier: LGPL-3.0-only
"""Schémas de validation, métriques et journal des essais."""

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

from src.config import ID_COL, RANDOM_STATE, SOURCE_COL, TARGETS

LOG_PATH = Path("experiments/experiments_log.csv")
LOG_FIELDS = [
    "timestamp", "model", "cv", "n_train", "features",
    "rmse_valence", "rmse_arousal", "rmse_mean", "mae_mean", "r2_valence", "r2_arousal",
    "lb_score", "note",
]


def cv_splits(X, scheme, n_folds=5):
    """Renvoie la liste des (train_idx, valid_idx).

    random       : KFold mélangé, si le test est un tirage aléatoire.
    group_source : un parlement entier en validation à chaque pli (robustesse inter-parlements).
    last_ids     : valide sur les 20 % d'id les plus élevés. Le test a des id qui suivent
                   ceux du train : ce schéma l'imite si le découpage est ordonné.
    """
    n = len(X)
    if scheme == "random":
        return list(KFold(n_folds, shuffle=True, random_state=RANDOM_STATE).split(X))
    if scheme == "group_source":
        groups = X[SOURCE_COL].values
        k = min(n_folds, len(np.unique(groups)))
        return list(GroupKFold(k).split(X, groups=groups))
    if scheme == "last_ids":
        order = np.argsort(X[ID_COL].values)
        cut = int(n * 0.8)
        return [(order[:cut], order[cut:])]
    raise ValueError(f"Schéma de validation inconnu : {scheme}")


def scores(y_true, y_pred):
    """RMSE, MAE et R² par cible. La métrique officielle reste à confirmer sur HFactory."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for j, t in enumerate(TARGETS):
        short = t.split("_")[0]
        out[f"rmse_{short}"] = mean_squared_error(y_true[:, j], y_pred[:, j]) ** 0.5
        out[f"r2_{short}"] = r2_score(y_true[:, j], y_pred[:, j])
    out["rmse_mean"] = (out["rmse_valence"] + out["rmse_arousal"]) / 2
    out["mae_mean"] = mean_absolute_error(y_true, y_pred)
    return out


def log_experiment(row):
    """Ajoute une ligne au journal (score CV ; le score leaderboard est à remplir à la main)."""
    LOG_PATH.parent.mkdir(exist_ok=True)
    new = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "lb_score": "", **row}
        w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if k in LOG_FIELDS})
