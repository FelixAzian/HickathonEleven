"""Prépare le témoin NRC sur l'échelle de la projection déjà déposée.

Depuis la racine du dépôt : python -m experiments.arousal_nrc_echelle
"""

import argparse
import csv
from itertools import groupby
from math import fsum
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import NamedTemporaryFile


VALENCE = "valence_chunks_weighted_mean"
AROUSAL = "arousal_chunks_weighted_mean"


def lire(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != ["id", VALENCE, AROUSAL]:
            raise ValueError(f"Colonnes inattendues dans {path}")
        ids, valence, arousal = [], [], []
        for ident, v, a in rows:
            score = float(a)
            if not ident.strip() or not 0 <= float(v) <= 1 or not 0 <= score <= 1:
                raise ValueError(f"Ligne invalide pour {ident!r} dans {path}")
            ids.append(ident)
            valence.append(v)
            arousal.append(score)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"Fichier vide ou identifiants dupliqués dans {path}")
    return ids, valence, arousal


def apparier_quantiles(nrc, projection):
    # Un même score NRC reçoit la moyenne des rangs correspondants de la
    # projection triée. L'identifiant ne sert jamais à départager des ex æquo.
    reference = sorted(projection)
    ordre = sorted(range(len(nrc)), key=nrc.__getitem__)
    scores = [0.0] * len(nrc)
    debut = 0
    for _, groupe in groupby(ordre, key=nrc.__getitem__):
        indices = list(groupe)
        fin = debut + len(indices)
        valeur = fsum(reference[debut:fin]) / len(indices)
        for indice in indices:
            scores[indice] = valeur
        debut = fin
    return scores


def main():
    data = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data)
    args = parser.parse_args()
    ids, valence, brut = lire(args.data / "submission_nrc.csv")
    ids_proj, valence_proj, ref = lire(args.data / "submission_arousal_projection.csv")
    with (args.data / "y_test_zero.csv").open(encoding="utf-8-sig", newline="") as f:
        template_ids = [r["id"] for r in csv.DictReader(f)]
    if ids != template_ids or ids_proj != ids:
        raise ValueError("Les identifiants doivent suivre l'ordre du template.")
    if any(float(a) != float(b) for a, b in zip(valence, valence_proj)):
        raise ValueError("La valence diffère entre les deux fichiers.")
    scores = apparier_quantiles(brut, ref)
    for nom, valeurs in [("NRC brut", brut), ("NRC rééchelonné", scores), ("Projection", ref)]:
        print(f"{nom} : moyenne {fmean(valeurs):.5f}, écart-type {pstdev(valeurs):.5f}")
    ecart = fmean(abs(a - b) for a, b in zip(scores, brut))
    print(f"Écart absolu moyen entre les deux essais NRC : {ecart:.5f}")
    output = args.data / "submission_arousal_nrc_echelle_projection.csv"
    with NamedTemporaryFile(dir=args.data, suffix=".tmp", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with staging.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", VALENCE, AROUSAL])
            writer.writerows(zip(ids, valence, scores))
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    print(f"{len(ids)} discours dans {output}")


if __name__ == "__main__":
    main()
