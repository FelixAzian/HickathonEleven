# Pré-enregistrement : sujets, émotion parlementaire et public

Rédigé **avant** tout résultat, le 28/11/2026 (horodatage du premier commit local de ce fichier). Toute déviation sera listée dans `RESULTS.md`, section « Déviations ».

## Question
Quand un sujet devient plus émotionnel au parlement, est-ce parce qu'on en parle plus (composition) ou parce qu'on en parle autrement (intra-sujet) ? Est-ce lié à l'attention du public (Google Trends) et de la presse (GDELT) pour ce sujet ?

## Données
- **Parlement :** x_train + x_test, 4 parlements. Discours de ≥ 20 mots, non procéduraux (`PROCEDURAL`, voir eda/eda_explore.py).
- **Sujets :** dictionnaires FR et EN (`topics/common.py`). Un sujet est attribué s'il y a ≥ 2 occurrences ou ≥ 1 pour 100 mots. Attribution multi-étiquette.
  - Sujets : immigration, climat, europe, santé, sécurité, économie, ia_numérique.
  - Indicateur à part `ai_strict`, pour H4.
- **Citoyens :** Google Trends (« Sujets »), mensuel, FR, GB, US, 2004+, export manuel.
- **Presse :** GDELT DOC 2.0, volume relatif et tonalité, mensuel, FR, UK, US, 2017–2024.

## Mesures
- **Émotionnalité (principale) :** `nrc_V_mean_abs_neutral`, l'intensité indépendante du signe, **si** sa validation EmoBank au niveau document donne r ≥ 0,3. Sinon, la valence `nrc_V_mean` devient la mesure principale.
- **Secondaires :** `nrc_V_mean` et `ctx_high_arousal_fraction`.
- **Part d'un sujet** = discours du sujet / discours du parlement dans le mois.
- **Cellule** = parlement × sujet × mois. Elle passe à NaN si elle contient moins de 20 discours. Un couple parlement × sujet est exclu s'il a moins de 24 mois valides.

## Hypothèses et tests
| | Hypothèse | Test | Famille de Holm |
|---|---|---|---|
| H1 | L'émotionnalité varie dans le temps à l'intérieur des sujets, pas seulement par composition | Décomposition shift-share ; pente intra-sujet (MCO sur le temps + effets fixes de mois calendaire, erreurs HAC) | 4 parlements × 7 sujets |
| H2 | L'attention citoyenne au mois t−1 prédit l'émotion parlementaire sur le sujet au mois t (et inversement) | Panel : effets fixes parlement×sujet et parlement×mois, variable dépendante retardée, erreurs groupées par parlement×sujet | 12 tests (3 variables publiques × 2 sens × 2 variables dépendantes : émotion, part) |
| H3 | Même question pour la presse (volume, tonalité) | Idem | Incluse dans les 12 tests |
| H4 | Choc ChatGPT (30/11/2022) : la part et l'émotion du sujet IA augmentent au parlement ; ordre de réaction entre presse, public et parlement | Étude d'événement + placebo de dates aléatoires | Descriptif si moins de 20 discours IA par trimestre |

## Règles de décision
- **Résultat principal :** p_Holm < 0,05 **et** placebo de sujets permutés p < 0,05 (500 permutations du sujet de la série publique dans chaque pays × mois) **et** même signe dans ≥ 3 des 4 robustesses. Les 4 robustesses sont :
  - décalages de 2 et 3 mois ;
  - sans 2020–2021 ;
  - émotion recalculée sans les mots du sujet (UK et US) ;
  - estimation par parlement.
- **Signal suggestif :** p brut < 0,05 sans satisfaire la règle ci-dessus.
- **Pas d'effet :** sinon. Ce cas est rapporté au même titre que les autres.

## Validations intermédiaires (portes)
- **Précision des sujets :** ≥ 80 % sur 25 discours par sujet et par langue, annotés à la main.
- **Précision GDELT :** ≥ 7 titres pertinents sur 10 par sujet et par pays.
- **Biais lexical :** corrélation ≥ 0,8 entre l'émotion mensuelle complète et l'émotion sans les mots du sujet (UK et US). Sinon, les résultats intra-sujet sont rapportés sur la version sans mots du sujet.
