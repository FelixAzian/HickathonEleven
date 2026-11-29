# Graphiques 2 et 4 : recommandations

Ce sont des conseils pour tes deux graphiques. Ce ne sont pas des analyses faites à ta place. Les chiffres de volumes viennent de notre corpus nettoyé (717 365 discours de 20 mots et plus, hors formules de procédure).

## À garder commun aux 4 graphiques
- **Les mêmes mesures d'émotion**, toutes validées sur EmoBank au niveau document :
  - valence `nrc_V_mean` (r = 0,83) ;
  - intensité `nrc_V_mean_abs_neutral` (r = 0,59) ;
  - arousal `ctx_high_arousal_fraction` (r = 0,38).

  Ce sont celles du papier : si tu en utilises une autre, il faudra la valider aussi.
- **La même unité :** des écarts-types, calculés à l'intérieur de chaque parlement. Les niveaux du lexique ne sont pas comparables entre le français et l'anglais, donc on ne compare jamais des niveaux bruts entre parlements.
- **Les mêmes thèmes :** ceux du dictionnaire de l'équipe, attribués par `topics/10_themes.py`.
  - Règle : au moins 2 occurrences, dont au moins 1 terme non polysémique.
  - Les mots qui désignent le parlement lui-même (« Sénat », « majorité »…) comptent comme polysémiques.
- **Les mêmes couleurs par parlement** que la page de résultats : Assemblée bleu, Sénat bordeaux, Communes vert, Congrès ocre.

## Graphique 2 : l'effet des événements ponctuels

### La méthode
Le plus simple est de reprendre celle de `topics/08_ai_case.py` (cas ChatGPT), pour que le papier n'ait qu'une seule méthode d'étude d'événement :
- **série :** émotion moyenne des discours du thème, par mois ;
- **niveau de référence :** les 12 mois avant l'événement, et l'écart à ce niveau est exprimé en écarts-types ;
- **fenêtre :** de −6 à +12 mois ;
- **placebo :** 500 dates tirées au hasard, en dehors de ±12 mois autour de l'événement. L'effet n'est retenu que s'il dépasse 95 % des placebos.

### Séparer « on en parle plus » et « on en parle autrement »
Pour chaque événement, trace deux courbes : la **part** du thème dans les discours, et son **intensité**.
- Dans nos résultats H1 à H3, le volume réagit souvent alors que le ton bouge peu.
- Si tes événements montrent la même chose, c'est cohérent avec le graphique 3. Sinon, c'est un résultat intéressant en soi.

### Les pièges
- **Le biais lexical.** Un événement apporte son vocabulaire : « guerre », « mort », « virus » sont notés comme émotionnels par le lexique. Un pic de ton peut donc venir du vocabulaire et pas de l'émotion.
  - Pour les Communes et le Congrès, recalcule le score sans les mots du thème et de l'événement, avec `opinion/nrc.py` et son argument `exclude=`.
  - En français, ce n'est pas possible avec notre lexique : à mettre dans les limites.
- **Le calendrier.** Certains mois sont presque vides : les vacances d'août, et les élections. Par exemple, l'Assemblée n'a que 42 discours en mars 2022 et presque rien d'avril à juin 2022.
  - L'invasion de l'Ukraine (24 février 2022) tombe pile dans ce trou à l'Assemblée. Utilise plutôt le Sénat ou le Congrès pour cet événement.
- **Le volume minimal.** Il faut au moins 20 discours du thème par mois dans le parlement choisi, sinon la courbe n'est que du bruit.

### Candidats, un par thème (à vérifier dans le corpus)
| Thème | Événement | Parlements les plus adaptés |
|---|---|---|
| Économie & emploi | faillite de Lehman Brothers, sept. 2008 | tous |
| Finances publiques | crise du plafond de la dette, juil.-août 2011 | Congrès |
| Retraites & social | 49.3 sur les retraites, 16 mars 2023 | Assemblée, Sénat |
| Immigration & asile | crise migratoire, sept. 2015 | tous |
| Europe & souveraineté | référendum Brexit, 23 juin 2016 | Communes |
| Climat & énergie | COP21 et Accord de Paris, déc. 2015 | tous |
| Santé & crise sanitaire | confinement, mars 2020 | Assemblée, Sénat, Congrès |
| Institutions & démocratie | 49.3 de mars 2023, ou motion de censure de déc. 2024 | Assemblée / Sénat |
| International & défense | invasion de l'Ukraine, févr. 2022 | Sénat, Congrès (pas l'Assemblée) |
| Numérique, IA & info | affaire Cambridge Analytica, mars 2018 | Communes, Congrès |

### Format proposé
- **Petits multiples :** 10 panneaux alignés sur t = 0, avec la courbe d'intensité et l'enveloppe placebo en gris.
- **Version plus percutante :** un nuage de points avec un point par thème, le délai jusqu'au pic en abscisse et l'amplitude du pic en ordonnée. On lit tout de suite quels sujets s'enflamment vite, et lesquels lentement.

## Graphique 4 : l'IA atténue-t-elle ou amplifie-t-elle les émotions ?

### Le shutdown américain n'est pas disponible après l'IA
Le Congrès s'arrête en **décembre 2024** dans nos données, donc le grand shutdown d'octobre-novembre 2025 n'y est pas. Discours mentionnant « shutdown » :

| Épisode | Discours |
|---|---|
| Octobre 2013 | 113 |
| Janvier 2019 | 52 |
| Septembre 2023 (quasi-shutdown) | 21 |

Septembre 2023 est trop tôt (ChatGPT a moins d'un an) et trop faible. Je te conseille de garder **2013 contre 2019** comme **paire placebo** : deux événements tous les deux avant l'IA. Elle montre l'écart « normal » entre deux débats comparables.

### L'agriculture, la paire principale
Discours mentionnant « agriculteurs » :

| Chambre | Avant l'IA | Après l'IA |
|---|---|---|
| Sénat | loi d'avenir agricole, avr. 2014 : 39 | loi d'orientation agricole, févr. 2025 : 52 |
| Assemblée | loi EGalim, mai 2018 : 64 | loi d'orientation agricole, mai 2024 : 160 |

Je recommande la **paire du Sénat** :
- en 2025, l'usage de ChatGPT est vraiment répandu ;
- la comparaison échappe au choc des législatives de juin 2022, qui a rendu l'Assemblée beaucoup plus conflictuelle. Avec l'Assemblée, un changement de ton pourrait venir de la nouvelle composition et pas de l'IA.

### Comment rendre la comparaison défendable
1. **Comparer à l'évolution générale du parlement (différence de différences).** Le ton de chaque parlement dérive de lui-même dans le temps : par exemple +1,9 % d'intensité à l'Assemblée entre 2007-2011 et 2020-2024. Il faut donc comparer :
   - le changement du débat agricole entre les deux dates,
   - au changement de l'ensemble des discours du même parlement entre les deux mêmes dates.
2. **Ajouter une paire placebo, tous les deux avant l'IA,** dans la même chambre si possible. Par exemple, au Sénat, la loi d'avenir de 2014 contre EGalim en 2018 (volume à vérifier). Un écart avant/après l'IA plus petit que l'écart placebo ne veut rien dire.
3. **Ne garder que les discours préparés.** Une IA ne peut écrire que des discours préparés à l'avance, pas les échanges improvisés. Garde les discours de 300 mots et plus (« discussion générale »), sinon l'effet est dilué.
4. **Regarder aussi le style, pas seulement l'émotion.** Un texte écrit par une IA est plus uniforme. Le jeu de données a déjà des variables pour le mesurer :
   - `type_token_ratio` et `hapax_type_fraction` (diversité du vocabulaire) ;
   - `mean_words_per_sentence` et `std_words_per_sentence` (longueur des phrases et sa variabilité).

   Si ces variables ne bougent pas, il n'y a aucun signe d'usage de l'IA, et une différence d'émotion ne peut pas lui être attribuée.
5. **Formuler prudemment.** Avec une seule paire d'événements, on écrit « compatible avec » ou « pas de signe de », jamais « l'IA atténue ».

## Ce que tu peux récupérer

### Les scripts (code, partageables)
| Fichier | Ce qu'il fait | Pour quel graphique |
|---|---|---|
| `topics/common.py` | chemins, mesures d'émotion, constantes | tous |
| `topics/01_prep_corpus.py` | corpus nettoyé (`topics/data/corpus.csv`) | tous |
| `topics/10_themes.py` | 10 thèmes du dictionnaire de l'équipe, et chahut (Assemblée) | 2 et 4 |
| `topics/08_ai_case.py` | étude d'événement : niveau de référence de 12 mois et placebo | 2 |
| `opinion/nrc.py` | recalcule le score NRC v2.1, avec `exclude=` pour retirer des mots | 2 (contrôle du biais lexical) |
| `eda/eda_explore.py` | filtre `PROCEDURAL` des formules de procédure | tous |

Pour tout régénérer, il faut `data/x_train_final.csv` et `data/x_test_final.csv` :

```
python topics/01_prep_corpus.py
python topics/10_themes.py
```

Le second prend environ 15 minutes sur 10 cœurs.

### Les données
- **Publiques, partageables librement :**
  - `topics/external/gdelt_monthly.csv` : attention et ton de la presse, par thème × pays × mois, de 2017 à 2024 ;
  - `topics/external/trends_monthly.csv` : Google Trends, par thème × pays × mois.

  Elles sont utiles pour le graphique 2, pour montrer si la presse ou les citoyens réagissent avant le parlement au même événement.
- **Dérivées des données du concours :** `topics/data/corpus.csv` et `topics/data/corpus_themes.csv`.
  - On peut se les passer en direct au sein de l'équipe, mais **jamais sur git** ni à l'extérieur (règlement, art. 13).
  - Elles sont déjà exclues par le `.gitignore`.
- **Le lexique NRC v2.1** n'est pas dans le dépôt (exclu de git). Il se télécharge sur le site de Saif Mohammad (NRC VAD Lexicon v2.1) et se place dans `opinion/external/nrc21/`.
