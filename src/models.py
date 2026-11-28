# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# SPDX-License-Identifier: LGPL-3.0-only
"""Modèles à deux sorties (valence, arousal), sans AutoML ni modèle pré-entraîné."""

from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline

from src.config import LGBM_PARAMS, RANDOM_STATE
from src.features import build_preprocessor


def make_regressor(name):
    """ridge : baseline linéaire, gère nativement les 2 sorties.
    lgbm : un LightGBM par cible.
    """
    if name == "ridge":
        return Ridge(alpha=10.0)
    if name == "lgbm":
        return MultiOutputRegressor(LGBMRegressor(random_state=RANDOM_STATE, **LGBM_PARAMS))
    raise ValueError(f"Modèle inconnu : {name}")


def make_pipeline(name, numeric_cols, word_tfidf=True, char_tfidf=True):
    """Prétraitement + régresseur dans un seul objet sklearn."""
    return Pipeline([
        ("prep", build_preprocessor(numeric_cols, word_tfidf, char_tfidf)),
        ("model", make_regressor(name)),
    ])
