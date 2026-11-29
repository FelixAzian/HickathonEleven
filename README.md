# Hi!ckathon #7 : Groupe 11

> The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center

Dépôt officiel du Hi!ckathon #7 : **TODO, ajouter le lien** (obligatoire si ce dépôt est public, voir le règlement).

Licence : LGPL v3 (fichier `LICENSE`).

**Site du projet : https://felixazian.github.io/HickathonEleven/** (dossier `docs/`, publié par GitHub Pages).

## Objectif

Prédire deux cibles par discours parlementaire, `valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean`, puis soumettre un CSV au format de `y_test_zero.csv` : `id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean`.

## Structure

```
train.py                 entraînement : validation croisée, journal, réentraînement complet
predict.py               inférence (prétraitement + prédiction) : le script de l'évaluation en direct
src/config.py            noms de colonnes, cibles, hyperparamètres : le seul fichier à adapter
src/data.py              chargement, séparation X / y, contrôle des colonnes
src/features.py          ColumnTransformer : variables fournies, date, parlement, TF-IDF + SVD
src/models.py            Ridge (baseline) et LightGBM, à deux sorties
src/evaluate.py          schémas de validation, métriques, journal des essais
scripts/make_fake_train.py  faux train synthétique pour tester sans HFactory (à supprimer ensuite)
experiments/experiments_log.csv  une ligne par essai ; colonne lb_score à remplir à la main

topics/                  étude « sujet × émotion × public » (tâche 2), scripts numérotés dans l'ordre d'exécution
topics/PREREG.md         pré-enregistrement ; topics/RESULTS.md : résultats et déviations
topics/notes/            notes de travail et textes du pitch
topics/viz/              agrégats exportés pour le site (aucun texte de discours)
docs/                    site GitHub Pages ; docs/data.js est généré par topics/17_build_site.py
```

Le prétraitement et le modèle sont dans un seul objet sklearn sauvegardé dans `models/model.joblib`. À l'inférence, rien n'est recalculé à la main : on recharge l'objet et on transforme.

## Utilisation

```bash
pip install -r requirements.txt

# Itérer vite sur un sous-échantillon
python train.py --train data/train.csv --model ridge --cv random --sample 100000 --note "baseline"
python train.py --train data/train.csv --model lgbm  --cv last_ids --sample 100000 --note "lgbm v1"

# Modèle final sur tout le train, sans CV
python train.py --train data/train.csv --model lgbm --skip-cv --out models/final.joblib

# Soumission au format du template (id et ordre des colonnes vérifiés)
python predict.py --model models/final.joblib --input data/x_test.csv \
    --output submission.csv --template data/y_test_zero.csv
```

Options utiles de `train.py` : `--no-word-tfidf` et `--no-char-tfidf` désactivent les blocs TF-IDF (ablations, ou si les familles E et I sont déjà fournies dans le vrai train).

### Schémas de validation (`--cv`)

| Schéma | Ce qu'il mesure | Quand l'utiliser |
| --- | --- | --- |
| `random` | KFold mélangé | Si le test est un tirage aléatoire |
| `group_source` | Un parlement entier en validation à chaque pli | Robustesse entre parlements (prix international, article) |
| `last_ids` | Validation sur les 20 % d'id les plus élevés | Les id du test suivent ceux du train : imite un découpage ordonné |

La métrique officielle n'est pas encore connue : le script affiche le RMSE, le MAE et le R² par cible.

## État au 28 novembre, 1h30

Testé de bout en bout sur `sample_x_test.csv` (10 000 lignes) avec un faux train synthétique :

- `predict.py` sur 10 000 lignes : environ 2,5 s (chargement 1 s, prétraitement 0,7 s, inférence 0,8 s)
- La sortie respecte le template : mêmes colonnes, même ordre d'id, aucune valeur manquante
- Une colonne manquante à l'inférence déclenche une erreur explicite

Les scores du faux train n'ont aucun sens : seule la plomberie est validée.

## À vérifier dès l'accès à HFactory

1. Nom et format du fichier de train, et présence des deux cibles
2. Métrique du leaderboard
3. Le train contient-il les familles TF-IDF E et I, et un texte traduit en anglais ? (absents de l'échantillon, qui a 218 colonnes au lieu de 342)
4. Le test est-il un tirage aléatoire ou un découpage par période ? Cela décide entre `random` et `last_ids`
5. Le TF-IDF caractères sur ~870 000 discours peut être long : mesurer le temps d'un fit sur `--sample 100000` avant de lancer le train complet

## Règles à respecter (extrait)

Python uniquement, aucun modèle pré-entraîné, aucun outil d'AutoML, calcul HFactory uniquement, pas de scraping, données ni diffusées ni conservées après le concours (d'où le `.gitignore`).
