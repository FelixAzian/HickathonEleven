# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# SPDX-License-Identifier: LGPL-3.0-only
"""Prétraitement : tout passe par un seul ColumnTransformer.

Il est ajusté sur le train puis sauvegardé avec le modèle. À l'inférence,
le même objet transforme les nouvelles lignes : aucun calcul à refaire à la main.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CHAR_TFIDF, DATE_COL, RANDOM_STATE, SOURCE_COL, SVD_COMPONENTS, TEXT_COL, WORD_TFIDF,
)


class DateFeatures(BaseEstimator, TransformerMixin):
    """Année, mois et nombre de jours depuis 1988 à partir de la colonne date."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        d = pd.to_datetime(pd.Series(np.asarray(X).ravel()), errors="coerce")
        days = (d - pd.Timestamp("1988-01-01")).dt.days
        return np.column_stack([d.dt.year, d.dt.month, days]).astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array(["year", "month", "days_since_1988"])


def _text_block(tfidf_params):
    return Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("svd", TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_STATE)),
    ])


def build_preprocessor(numeric_cols, word_tfidf=True, char_tfidf=True):
    """Construit le prétraitement.

    numeric_cols : variables précalculées fournies (familles A à H).
    word_tfidf / char_tfidf : recalcule les familles TF-IDF + SVD sur le texte.
    """
    blocks = [
        ("num", StandardScaler(), numeric_cols),
        ("date", DateFeatures(), [DATE_COL]),
        ("source", OneHotEncoder(handle_unknown="ignore"), [SOURCE_COL]),
    ]
    if word_tfidf:
        blocks.append(("tfidf_word", _text_block(WORD_TFIDF), TEXT_COL))
    if char_tfidf:
        blocks.append(("tfidf_char", _text_block(CHAR_TFIDF), TEXT_COL))
    return ColumnTransformer(blocks, sparse_threshold=0.0, n_jobs=1)
