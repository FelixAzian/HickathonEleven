# Hi!ckathon #7 : Groupe 11

Team score : Felix, Gabriel.

Team question : Maëlyne, Lou, Léo, Nicolas.

Prédire la valence et l’activation de discours parlementaires. La soumission contient `id`, `valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean`, au format de `data/y_test_zero.csv`.

## Données et scripts

- `sample_x_test.csv` contient 10 000 discours pour explorer les features. Les fichiers complets et les exports HTML restent dans `data/`, ignoré par Git.
- Les scripts Polars et de visualisation à partager vont dans `scripts/`. Les essais vont dans `experiments/`.
- L’entraînement nécessite les deux cibles, absentes de `x_train_final.csv`. `train.py` et `predict.py` dépendent de modules `src/` encore absents du dépôt.

## Concours et licence

Le concours impose Python et HFactory pour les calculs. Les modèles pré-entraînés, l’AutoML et le scraping sont interdits. Les données restent privées et doivent être supprimées à la fin du concours.
