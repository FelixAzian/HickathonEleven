# Pilote UK 2015–2019 : l'émotion des députés et celle des citoyens s'influencent-elles ?

## Verdict
**Non concluant en l'état**, pour la valence comme pour l'arousal, sur tous sujets comme sur le seul Brexit.

Aucun test de précédence (Granger) ne reste significatif après correction pour tests multiples (Holm, 16 tests). Les réactions aux événements ne se distinguent pas de dates tirées au hasard, sauf pour la valence parlementaire.

Il y a cependant **un signal cohérent, non robuste, dans le sens citoyens → parlement** (détail plus bas). Il justifie une étude mieux dimensionnée, pas une conclusion.

## Données
| | Source | Volume (2015-06 → 2019-12) |
|---|---|---|
| Parlement | Chambre des communes (x_train + x_test) | 57 523 prises de parole, dont 51 168 retenues (≥ 20 mots, non procédurales), environ 280 par semaine de session |
| Citoyens | Pétitions publiées, API officielle petition.parliament.uk (législatures 2015–17 et 2017–19) | 15 541 pétitions, environ 65 par semaine, dont environ 8 par semaine sur le Brexit |

Les 25 916 pétitions rejetées sont exclues : elles n'ont pas de date d'ouverture. Aucun champ nominatif n'est conservé.

## Instrument de mesure
Lexique NRC VAD v2.1, ramené sur [0, 1] par (x+1)/2. Le même code est appliqué aux discours et aux pétitions.
- **Il reproduit les features fournies :** r = 0,94 (valence) et 0,90 (arousal) avec `nrc_V_mean` et `nrc_A_mean`.
- **Validation externe sur EmoBank** (phrases notées par des humains) :

| Niveau | Valence | Arousal |
|---|---|---|
| Phrase isolée (n = 9 288) | 0,46 | 0,18 |
| Moyenne par document de ≥ 10 phrases (n = 109) | **0,83** | **0,38** |

**Modification du protocole, signalée comme telle :** le seuil de validité (r ≥ 0,3) devait s'appliquer au niveau phrase. Après avoir vu le résultat, nous l'avons appliqué au niveau document. Ce niveau correspond à notre unité d'analyse, puisque nos courbes sont des moyennes hebdomadaires. Les deux chiffres sont donnés. L'arousal reste mesuré de façon modeste.

## Résultats
**1. Précédence (Granger, VAR avec volumes en contrôle).** p brut, puis p corrigé par Holm :

| | Parlement → citoyens | Citoyens → parlement |
|---|---|---|
| Valence, hebdo (n = 148) | 0,73 | **0,033** → 0,50 |
| Valence, mensuel (n = 44) | 0,20 | 0,068 → 0,88 |
| Arousal, mensuel (n = 44) | 0,54 | **0,004** → 0,059 |
| Valence Brexit, mensuel | 0,043 → 0,60 | 0,77 |

Les placebos (série citoyenne décalée d'un an) ne sont pas significatifs.

**2. Corrélations croisées pré-blanchies** ([11_ccf_all.png](figures/11_ccf_all.png)) :
- en mensuel, la valence citoyenne **précède** la valence parlementaire de 1 à 5 mois (r ≈ 0,3 à 0,43, au-dessus de l'intervalle à 95 %) ;
- rien de comparable dans l'autre sens.

C'est cohérent avec Granger, mais cela porte sur n = 43 mois et sur plusieurs décalages testés : un faux positif reste possible.

**3. Études d'événements** (7 événements Brexit, comparés à 1 000 tirages de 7 dates au hasard) :
- seule la valence parlementaire réagit plus qu'à une date quelconque (p = 0,04) ;
- les citoyens, non (p = 0,31) ;
- sur le sous-ensemble Brexit, rien n'est significatif.

**4. Attention du public (Google Trends UK : « Brexit », « European Union », « Theresa May », hebdomadaire)**
- **L'attention réagit nettement aux 7 événements** (placebo p = 0,006 ; 0,026 ; < 0,001), avec un pic 1 à 3 semaines après.
  - Cela valide la liste d'événements : ce sont de vrais chocs pour le public.
  - Mais **l'émotion, elle, ne bouge pas plus qu'à une date quelconque**, ni chez les députés ni dans les pétitions.
- **Granger attention ↔ émotion :** rien ne survit à Holm (18 tests). La plus petite valeur, attention Brexit → valence des pétitions en mensuel, passe de p = 0,004 en brut à 0,13 corrigé.
- **Fragilité :** le p de l'étude d'événements pour la valence parlementaire passe de 0,041 à 0,063 quand on change simplement le tirage aléatoire des dates placebo. Ce résultat est à la limite et ne doit pas être mis en avant.

## Pourquoi on ne peut pas conclure
- **Puissance statistique :** 148 semaines exploitables (vacances parlementaires exclues), 44 mois. Pour le Brexit, il ne reste que 35 semaines avec au moins 10 pétitions.
- **7 événements**, c'est peu pour une étude d'événements.
- **Pétitionnaires ≠ population**, et le genre « pétition » n'est pas le genre « débat ». Seules les dynamiques sont comparables, pas les niveaux.
- **Seule la date d'ouverture est connue**, pas la dynamique des signatures.
- **Le lexique ignore** le contexte, la négation et l'ironie. L'arousal est faiblement validé.
- **Granger mesure une précédence, pas une causalité.**

## Ce que cela implique pour la suite
1. La piste **citoyens → parlement** est la seule qui ressorte. Elle vaut d'être testée avec plus de puissance : séries quotidiennes ou plus longues, autre source citoyenne (Google Trends, sondages), autres pays.
2. Le pipeline est réutilisable tel quel, et l'instrument est validé pour la valence.
3. Résultats expérimentaux, à visée pédagogique. Ils ne constituent un jugement sur aucune personne (art. 7 bis du règlement).

Fichiers : `opinion/data/results.csv`, `opinion/data/event_study.csv`, `opinion/data/verdict.txt`, figures dans `opinion/figures/`.
