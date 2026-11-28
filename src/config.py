# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# SPDX-License-Identifier: LGPL-3.0-only
"""Configuration centrale : noms de colonnes, cibles et réglages par défaut.

Tout ce qui dépend du format des données est ici. Si les vraies données de
HFactory ont d'autres noms de colonnes, c'est le seul fichier à modifier.
"""

ID_COL = "id"
TEXT_COL = "clean_text"  # texte en langue d'origine (FR pour Sénat/Assemblée)
DATE_COL = "date"
SOURCE_COL = "source"  # assemblee, senat, uk_commons, us_congress

# Les deux colonnes du template de soumission (y_test_zero.csv), dans cet ordre.
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]

# Colonnes qui ne sont jamais utilisées comme variables numériques.
NON_FEATURE_COLS = [ID_COL, TEXT_COL, DATE_COL, SOURCE_COL, *TARGETS]

RANDOM_STATE = 42

# TF-IDF + SVD recalculés sur `clean_text` (familles E et I absentes de l'échantillon).
# max_features limite la mémoire et le temps sur ~870k discours.
WORD_TFIDF = dict(ngram_range=(1, 2), min_df=5, max_features=50_000, sublinear_tf=True)
CHAR_TFIDF = dict(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=50_000, sublinear_tf=True)
SVD_COMPONENTS = 64

LGBM_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=1.0,
    n_jobs=-1,
    verbose=-1,
)
