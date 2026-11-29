# Audit et etude de transfert (28 novembre 2026)

## Donnees disponibles

- `x_train_final.csv` et `x_test_final.csv` ont les memes 218 colonnes : 214 features numeriques, `id`, `clean_text`, `date` et `source`. Aucune cible n'est disponible dans le train.
- Le dictionnaire en decrit 342. Les 128 features absentes sont exactement les familles E (64 `tfidf_svd_*`) et I (64 `char_tfidf_svd_*`). Leurs transformateurs ajustes ne sont pas fournis.
- `y_test_sample.csv` a 372 812 lignes et les memes IDs, dans le meme ordre, que `x_test_final.csv`. Ses deux colonnes de prediction valent zero partout : c'est un gabarit, pas un jeu de labels ni une definition des cibles.
- Les colonnes `glove_mean_*` sont presentes, mais le checkpoint et la tokenisation exacts ne sont pas fournis. On ne peut pas creer des features externes dans le meme espace de facon justifiee.
- Le reglement local interdit les modeles pre-entraines et la reconstitution des cibles cachees. Aucun modele telecharge n'est utilise dans cette etude. L'autorisation d'utiliser des corpus externes pour une soumission reste a confirmer.

## Experience controlee

`scripts/train_transfer.py` ajuste un TF-IDF mot (unigrammes et bigrammes) et une regression Ridge depuis zero sur deux corpus a annotations humaines independantes. Les donnees sont separees par document (EmoBank) ou date (discours canadiens) **avant** l'ajustement du vectoriseur. L'hyperparametre est choisi sur un jeu de developpement distinct ; les resultats ci-dessous viennent d'un jeu test jamais utilise pour le choix.

| Corpus d'entrainement et de test | CCC valence | CCC arousal |
| --- | ---: | ---: |
| EmoBank, test par document (1 413 phrases) | 0,385 | 0,192 |
| Parlement canadien, test par date (210 extraits) | 0,562 | 0,382 |

Ces valeurs ne sont **pas** des scores du concours. Les notes EmoBank sont transformees de l'echelle 1-5 vers 0-1, et les notes canadiennes de 0-10 vers 0-1 ; cela ne prouve pas que les cibles Hi!ckathon suivent la meme definition ou calibration.

Le transfert direct confirme un decalage important :

| Modele entraine sur | Evaluation sur | Pearson valence | Pearson arousal |
| --- | --- | ---: | ---: |
| EmoBank | Discours canadiens | 0,319 | 0,137 |
| Discours canadiens | EmoBank | 0,144 | 0,058 |

Sur 1 000 discours Hi!ckathon non etiquetes par source, le vocabulaire TF-IDF du modele canadien reconnait en moyenne environ 3 termes par texte francais, contre 50-56 pour les deux sources anglophones. Le modele EmoBank en reconnait 5 contre 70-75. Les predictions francaises de ces modeles sont donc essentiellement des extrapolations. Ces diagnostics ne mesurent aucune qualite predictive sur le concours.

## Decision

Les scores de valence 0,27-0,28 et d'arousal 0,12 de nos fichiers precedents ne permettent pas de choisir une nouvelle calibration sans vraies cibles. L'etude montre qu'un modele externe peut apprendre sur son propre corpus, mais son transfert et sa couverture linguistique ne justifient pas une nouvelle soumission automatique. Le CSV precedent reste inchange.

Pour avancer de maniere fiable, il faut obtenir **la definition exacte des deux cibles `chunks_weighted_mean`** (annotation humaine, lexique ou modele, normalisation, poids des chunks, langue) et soit un petit jeu de validation etiquete autorise, soit le protocole officiel qui permet d'en construire un. Confirmer aussi si l'entrainement depuis zero sur des corpus externes est autorise. Une fois cela clarifie, comparer par cible l'ancien modele et un modele supervise sur le meme jeu de validation, avec CCC, Pearson, moyenne et ecart-type des predictions, avant toute soumission.
