# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# SPDX-License-Identifier: LGPL-3.0-only
"""Inférence : prétraitement + prédiction, puis CSV au format du template.

C'est le script à lancer pendant l'évaluation du code (10 000 lignes en direct).

Exemples :
    python predict.py --model models/model.joblib --input data/x_test.csv --output submission.csv \
        --template data/y_test_zero.csv
    python predict.py --model models/model.joblib --input data/sample_x_test.csv --output preds_sample.csv
"""

import argparse
import time

import joblib
import numpy as np
import pandas as pd

from src.config import ID_COL
from src.data import check_columns, load_table


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/model.joblib")
    p.add_argument("--input", required=True, help="Fichier de variables (même format que sample_x_test.csv)")
    p.add_argument("--output", default="submission.csv")
    p.add_argument("--template", default=None, help="y_test_zero.csv : vérifie les id et l'ordre des colonnes")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.perf_counter()

    bundle = joblib.load(args.model)
    pipe, targets = bundle["pipeline"], bundle["targets"]
    X = load_table(args.input)
    check_columns(X, bundle["feature_columns"])
    t_load = time.perf_counter()

    # Les deux étapes sont chronométrées séparément, comme à l'évaluation.
    Z = pipe.named_steps["prep"].transform(X)
    t_prep = time.perf_counter()
    pred = pipe.named_steps["model"].predict(Z)
    pred = np.clip(pred, bundle["y_min"], bundle["y_max"])  # reste dans l'intervalle vu au train
    t_inf = time.perf_counter()

    out = pd.DataFrame(pred, columns=targets)
    out.insert(0, ID_COL, X[ID_COL].values)

    if args.template:
        tpl = pd.read_csv(args.template)
        assert list(tpl.columns) == list(out.columns), f"Colonnes différentes du template : {list(tpl.columns)}"
        missing = set(tpl[ID_COL]) - set(out[ID_COL])
        assert not missing, f"{len(missing)} id du template sans prédiction"
        out = tpl[[ID_COL]].merge(out, on=ID_COL, how="left")  # même ordre que le template

    out.to_csv(args.output, index=False)
    print(f"{len(out):,} prédictions écrites dans {args.output}")
    print(f"Chargement {t_load - t0:.2f} s | prétraitement {t_prep - t_load:.2f} s | "
          f"inférence {t_inf - t_prep:.2f} s | total {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
