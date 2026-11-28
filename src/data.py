# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# SPDX-License-Identifier: LGPL-3.0-only
"""Chargement des données et séparation variables / cibles."""

from pathlib import Path

import pandas as pd

from src.config import NON_FEATURE_COLS, TARGETS


def load_table(path):
    """Lit un fichier .csv, .parquet ou .xlsx et renvoie un DataFrame."""
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def split_xy(df):
    """Sépare les variables (X) des cibles (y). y vaut None si les cibles sont absentes."""
    has_targets = all(t in df.columns for t in TARGETS)
    y = df[TARGETS].astype(float) if has_targets else None
    X = df.drop(columns=[t for t in TARGETS if t in df.columns])
    return X, y


def numeric_feature_columns(df):
    """Toutes les colonnes numériques fournies, hors id et cibles."""
    return [
        c for c in df.select_dtypes(include="number").columns
        if c not in NON_FEATURE_COLS
    ]


def check_columns(X, expected):
    """Vérifie qu'un fichier d'inférence contient toutes les colonnes vues à l'entraînement."""
    missing = [c for c in expected if c not in X.columns]
    if missing:
        raise ValueError(
            f"{len(missing)} colonnes vues à l'entraînement manquent dans le fichier "
            f"d'inférence, par exemple : {missing[:10]}"
        )
