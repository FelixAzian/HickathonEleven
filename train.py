# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# SPDX-License-Identifier: LGPL-3.0-only
"""Entraînement : validation croisée, journal des essais, puis réentraînement sur tout le train.

Exemples :
    python train.py --train data/train.csv --model ridge --cv random
    python train.py --train data/train.csv --model lgbm --cv last_ids --note "toutes familles"
    python train.py --train data/train.csv --model lgbm --skip-cv --out models/final.joblib
"""

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone

from src.config import RANDOM_STATE, TARGETS
from src.data import load_table, numeric_feature_columns, split_xy
from src.evaluate import cv_splits, log_experiment, scores
from src.models import make_pipeline


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, help="Fichier d'entraînement (csv/parquet) avec les 2 cibles")
    p.add_argument("--model", default="ridge", choices=["ridge", "lgbm"])
    p.add_argument("--cv", default="random", choices=["random", "group_source", "last_ids"])
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--no-word-tfidf", action="store_true", help="Désactive TF-IDF mots + SVD")
    p.add_argument("--no-char-tfidf", action="store_true", help="Désactive TF-IDF caractères + SVD")
    p.add_argument("--sample", type=int, default=None, help="Sous-échantillon pour itérer vite")
    p.add_argument("--skip-cv", action="store_true", help="Réentraîne directement sur tout le train")
    p.add_argument("--out", default="models/model.joblib")
    p.add_argument("--note", default="")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.perf_counter()

    df = load_table(args.train)
    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=RANDOM_STATE)
    df = df.reset_index(drop=True)
    X, y = split_xy(df)
    if y is None:
        raise ValueError(f"Cibles absentes du fichier d'entraînement : {TARGETS}")

    num_cols = numeric_feature_columns(X)
    word, char = not args.no_word_tfidf, not args.no_char_tfidf
    features = f"num{len(num_cols)}+date+source" + ("+tfidf_word" if word else "") + ("+tfidf_char" if char else "")
    print(f"{len(df):,} lignes, {len(num_cols)} variables numériques, blocs : {features}")

    pipe = make_pipeline(args.model, num_cols, word, char)

    if not args.skip_cv:
        oof = np.full(y.shape, np.nan)
        for k, (tr, va) in enumerate(cv_splits(X, args.cv, args.n_folds), 1):
            m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
            oof[va] = m.predict(X.iloc[va])
            s = scores(y.iloc[va], oof[va])
            print(f"  pli {k} : RMSE valence {s['rmse_valence']:.4f}, arousal {s['rmse_arousal']:.4f}")
        mask = ~np.isnan(oof).any(axis=1)
        s = scores(y.values[mask], oof[mask])
        print(f"CV {args.cv} : RMSE moyen {s['rmse_mean']:.4f} | R² valence {s['r2_valence']:.3f}, arousal {s['r2_arousal']:.3f}")
        log_experiment({"model": args.model, "cv": args.cv, "n_train": len(df), "features": features,
                        "note": args.note, **s})

    pipe.fit(X, y)
    bundle = {
        "pipeline": pipe,
        "feature_columns": list(X.columns),
        "targets": TARGETS,
        "y_min": y.min().values,
        "y_max": y.max().values,
        "model_name": args.model,
        "features": features,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out, compress=3)
    print(f"Modèle sauvegardé : {args.out} ({time.perf_counter() - t0:.1f} s au total)")


if __name__ == "__main__":
    main()
