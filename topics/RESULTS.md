# Sujets, émotion parlementaire et public : résultats

> **État : version complète du 28/11 au soir.** Toutes les hypothèses sont traitées. Résultats figés sous réserve de relecture.
>
> Pré-enregistrement : [PREREG.md](PREREG.md). Tri des résultats : [results_register.csv](results_register.csv). Données de la maquette : [viz/data.json](viz/data.json).

## Question
Quand un sujet devient plus émotionnel au parlement, est-ce parce qu'on en parle **plus** (composition) ou parce qu'on en parle **autrement** (intra-sujet) ? Ces évolutions sont-elles liées à l'attention du **public** (Google Trends) et de la **presse** (GDELT) pour ce sujet ?

## En bref
1. **La hausse d'émotionnalité est un changement de ton général, pas un déplacement vers des sujets émotionnels.**
   - Dans les trois parlements où l'intensité émotionnelle augmente (Congrès +6,7 %, Assemblée +1,9 %, Communes +1,5 %), 87 à 98 % de la hausse se produit *à l'intérieur* des sujets.
   - Elle se produit surtout dans les discours hors de nos 7 sujets : le ton se durcit partout.
   - Au Sénat, l'intensité est stable (+0,4 %).
2. **La santé est le seul sujet qui s'émotionnalise dans plusieurs parlements :** Assemblée +1,03, Sénat +0,49, Congrès +0,46 écart-type par décennie. C'est robuste après correction pour 32 tests et au contrôle lexical (US).
3. **Au Congrès, l'économie s'émotionnalise (+0,45 ET/décennie) et le climat se « refroidit » (−0,51**, sur seulement 28 mois exploitables).
4. **H2/H3 (lien avec le public et la presse) : aucun lien démontré.**
   - Ni l'attention des citoyens, ni l'attention ou la tonalité de la presse ne précèdent l'émotion parlementaire sur un sujet, et l'inverse n'est pas vrai non plus. Aucun des 12 tests ne passe la correction de Holm.
   - **Signal le plus fort, non significatif selon nos règles :** quand la presse parle plus d'un sujet, les députés en parlent plus le mois suivant (β = +0,17 ET, p = 0,057, placebo p < 0,002). C'est un effet d'agenda, pas d'émotion.
5. **Le choc ChatGPT ne peut pas être analysé de façon inférentielle :** il n'y a que 2 à 4 discours sur l'IA par trimestre dans le corpus. À titre descriptif, la presse et les citoyens réagissent avant les parlements.

## Données et mesures
| Élément | Détail |
|---|---|
| Corpus | x_train + x_test, 4 parlements. **717 365 discours** retenus sur 1 242 708 (≥ 20 mots, formules procédurales exclues, dates valides). Assemblée 2007–2024, Sénat 1996–2026, Communes 1988–2019, Congrès 1994–2024 |
| Sujets | Dictionnaires FR et EN (`common.py`) : immigration, climat, Europe, santé, sécurité, économie, IA/numérique. Un sujet est attribué si le discours contient **≥ 2 mots-clés** ; un discours peut avoir plusieurs sujets |
| Émotionnalité | **Intensité** = `nrc_V_mean_abs_neutral`, l'écart moyen des mots au neutre (lexique NRC VAD v2.1, indépendant du signe). Secondaires : valence, arousal |
| Citoyens | Google Trends, mensuel 2004–2025, FR, UK, US. 30 séries exportées à la main, dont 16 réexportées seules pour garder une bonne résolution |
| Presse | GDELT DOC 2.0 (API gratuite), 2017–2024. Attention = part de la couverture nationale consacrée au sujet. Tonalité = moyenne mensuelle |

## Validations (portes)
| Porte | Critère | Résultat |
|---|---|---|
| Corpus | Plages de dates conformes à l'EDA | ✅ |
| Validité de l'intensité | EmoBank (notes humaines), r ≥ 0,3 au niveau document | ✅ r = 0,59 (0,27 au niveau phrase) |
| Plausibilité des sujets | Pics attendus | ✅ Santé en mars-juin 2020 (part ×3), Europe au UK en 2016-2019 (×2), crise de 2008 dans l'économie US |
| Précision des sujets | Audit manuel de 400 discours, ≥ 80 % par sujet × langue | ✅ santé, économie (FR et EN), sécurité, climat et Europe (EN). ❌ **climat, Europe et sécurité en FR** (65–71 %) → **exclus des résultats principaux** |
| Biais lexical | Émotion avec et sans les mots du sujet, corrélation ≥ 0,8 (UK et US) | ✅ 0,88 à 1,00 |
| Estimateur de panel | Données simulées | ✅ effet injecté de 0,30 retrouvé (0,29) ; effet nul non détecté (p = 0,49) |
| Volume IA (H4) | ≥ 20 discours IA par trimestre | ❌ 2 à 4 → descriptif seulement |

## H1 : on en parle plus ou autrement ?
**Décomposition (Bennet, exacte)**, 5 premières contre 5 dernières années de chaque parlement :

| Parlement | Périodes | Variation d'intensité | Composition | Intra-sujet | Part intra-sujet |
|---|---|---|---|---|---|
| Congrès | 1994-98 → 2020-24 | **+6,7 %** | +0,0010 | +0,0063 | 87 % |
| Assemblée | 2007-11 → 2020-24 | +1,9 % | +0,0003 | +0,0017 | 87 % |
| Communes | 1988-92 → 2015-19 | +1,5 % | +0,0000 | +0,0016 | 98 % |
| Sénat | 1996-00 → 2022-26 | +0,4 % | +0,0006 | −0,0002 | n.s. |

- **L'effet intra-sujet vient d'abord des discours hors de nos 7 sujets :** catégorie « autre », 5,3 ‰ sur 6,3 ‰ aux US et 1,5 ‰ sur 1,7 ‰ à l'Assemblée. C'est un durcissement du ton général.
- **L'effet de composition le plus visible :** la montée de la santé (Covid) et, en France, du climat, deux sujets plus chargés que la moyenne.

**Tendances intra-sujet** (pente en écarts-types par décennie ; mois avec ≥ 20 discours ; erreurs HAC ; correction de Holm sur 32 tests) :

| | Assemblée | Sénat | Communes | Congrès |
|---|---|---|---|---|
| Santé | **+1,03** ✔ | **+0,49** ✔ | +0,01 | **+0,46** ✔ |
| Économie | +0,15 | −0,15 | −0,26 | **+0,45** ✔ |
| Climat | (+0,46, précision insuffisante) | (+0,59, précision insuffisante) | +0,32 | **−0,51** ✔ (28 mois) |
| Europe | (+0,19, précision insuffisante) | données insuffisantes | −0,11 | absent |
| Sécurité | données insuffisantes | données insuffisantes | +0,02 | +0,08 |

✔ = robuste (Holm et contrôle lexical). Figures : `figures/04_decomposition.png` et `figures/04_within_trend_matrix.png`.

## H2/H3 : lien avec l'attention du public et de la presse
**Modèle :** panel parlement × sujet × mois, 13 couples parlement × sujet exploitables.
- Effets fixes parlement×sujet et parlement×mois, variable dépendante retardée, erreurs standard groupées par parlement × sujet.
- Variables en z-score à l'intérieur de chaque série.
- 500 permutations placebo (sujets mélangés à l'intérieur de chaque pays × mois).
- Correction de Holm sur 12 tests.
- Échantillon « citoyens » : 2004+ ; échantillon « presse » : 2017–2024.

| Public | Variable parlementaire | Public → parlement (β, IC 95 %) | p | Placebo | Parlement → public (β) | p |
|---|---|---|---|---|---|---|
| Attention citoyenne (Trends) | émotion | +0,008 [−0,05 ; +0,07] | 0,78 | 0,85 | +0,052 | 0,25 |
| Attention citoyenne (Trends) | part du sujet | +0,036 [−0,06 ; +0,13] | 0,48 | 0,20 | −0,004 | 0,88 |
| Attention presse (GDELT) | émotion | −0,113 [−0,27 ; +0,05] | 0,19 | 0,08 | −0,011 | 0,91 |
| Attention presse (GDELT) | **part du sujet** | **+0,175 [−0,01 ; +0,34]** | **0,057** | **< 0,002** | +0,008 | 0,85 |
| Tonalité presse (GDELT) | émotion | +0,069 [−0,10 ; +0,23] | 0,43 | 0,36 | −0,061 | 0,36 |
| Tonalité presse (GDELT) | part du sujet | −0,032 [−0,19 ; +0,13] | 0,70 | 0,60 | +0,024 | 0,63 |

n = 274 à 2 468 cellules mensuelles. p corrigés (Holm) : tous ≥ 0,68.

**Lecture :**
- **Émotion.** Aucun lien avec le public, dans aucun sens. Côté citoyens, l'intervalle de confiance exclut un effet supérieur à environ 0,07 ET : c'est un « non » assez précis. Côté presse, les échantillons sont plus petits et les intervalles plus larges ; on ne peut pas exclure un effet modéré.
- **Agenda.** Le seul signal cohérent : **l'attention de la presse pour un sujet précède la part de ce sujet dans les débats** le mois suivant.
  - Il va dans le même sens dans les 3 tests de robustesse ; aucune des 500 permutations ne donne un effet aussi fort ; il ne va pas dans le sens inverse.
  - Mais p = 0,057 avant correction, donc il **ne franchit pas nos règles pré-enregistrées**. On le présente comme une piste, pas comme une démonstration.
  - Il est compatible avec la théorie de l'*agenda-setting* : la presse influencerait **de quoi** parlent les députés, pas **le ton** sur lequel ils en parlent.
- **Limite spécifique.** Les estimations par parlement ne sont pas calculables pour la France : seulement 2 sujets valides (santé, économie), donc trop peu de groupes.

## H4 : le choc ChatGPT (descriptif)
Premier mois où chaque série dépasse +2 écarts-types par rapport aux 12 mois précédant novembre 2022 :

| | Citoyens (Trends) | Presse (GDELT) | Parlement (part des discours IA) |
|---|---|---|---|
| France / Assemblée | décembre 2022 | janvier 2023 | mars 2023 |
| US / Congrès | avril 2023 | **novembre 2022** | avril 2023 |
| Sénat | décembre 2022 | janvier 2023 | octobre 2022, *avant* ChatGPT : bruit (environ 3 discours par trimestre) |

Lecture prudente : **le public et la presse réagissent avant les parlements**, avec 2 à 5 mois d'écart. Avec si peu de discours, c'est une illustration, pas une preuve. Figure : `figures/08_chatgpt.png`.

## Déviations par rapport au pré-enregistrement
1. **Règle d'attribution des sujets.** La règle « ≥ 2 mots-clés **ou** ≥ 1 pour 100 mots » est devenue « **≥ 2 mots-clés** », après l'audit : avec un seul mot-clé, la précision n'était que de 64 %.
2. **Dictionnaires FR corrigés.** Climat : suppression de « écologiste » (le groupe parlementaire). Sécurité : « police » seul remplacé par « police nationale », « forces de l'ordre », etc.
   - Ces deux corrections ont été choisies sur l'échantillon d'audit lui-même, donc la précision estimée est optimiste.
3. **Trends.** 16 séries réexportées seules : une fois normalisées avec d'autres sujets, elles tombaient à 0–1.
4. **GDELT.**
   - L'attention est mesurée par la « Volume Intensity » par pays, avec une requête par sujet, à cause des limites de l'API.
   - L'audit de précision des titres de presse a été abandonné, faute de quota.
   - La tonalité a été récupérée en entier (7 sujets × 3 pays), mais avec de longs délais dus aux limites de l'API.
5. **EmoBank.** La validation se fait au niveau document, l'unité d'analyse. Les deux niveaux sont rapportés.

## Limites et biais
- **Mesure.** Le lexique ignore le contexte, la négation et l'ironie. L'intensité n'est qu'**modestement** validée (r = 0,59 agrégé). Les features FR sont calculées sur une traduction anglaise : le contrôle lexical est impossible pour la France.
- **Sujets.**
  - Les dictionnaires ont une précision vérifiée, mais pas leur **rappel**. Les sujets rares (immigration, IA) ont donc trop peu de discours.
  - L'audit ne montrait que les 800 premiers caractères de chaque discours : la précision est probablement sous-estimée.
- **Corpus.** C'est un échantillon équilibré par parlement, pas l'intégralité des débats. Les volumes ne mesurent pas l'activité parlementaire, seulement des parts.
- **Public.**
  - Trends mesure l'**attention**, pas l'émotion, et ne couvre que les internautes.
  - L'échelle 0–100 de Trends est relative et rééchantillonnée par Google, donc pas parfaitement reproductible.
  - GDELT couvre surtout la presse en ligne, avec une traduction automatique.
- **Inférence.** Une relation décalée dans un panel à effets fixes indique une **précédence, pas une causalité**. Les placebos et la correction de Holm limitent les faux positifs, sans les exclure.
- **Éthique (art. 7 bis).** Analyse uniquement agrégée, aucune attribution à une personne. Résultats expérimentaux, à visée pédagogique.

## Résultat négatif associé
Pilote « pétitions UK 2015-2019 contre Communes » (`opinion/RESULTS.md`) : **non concluant** (148 semaines, aucun test significatif après Holm). C'est ce manque de puissance qui a motivé le passage à un panel par sujet.

## Reproduire
```
python topics/01_prep_corpus.py      # corpus
python topics/02_assign_topics.py    # sujets (+ audit à remplir), puis 02b/02c
python topics/03_lexical_check.py    # contrôle du biais lexical
python topics/04_decompose.py        # H1
python topics/05_fetch_gdelt.py      # presse (lent : limites de l'API)
python topics/05_load_trends.py      # citoyens (exports manuels)
python topics/06_build_panel.py && python topics/07_panel_models.py   # H2/H3
python topics/08_ai_case.py          # H4
python topics/09_export.py           # registre + données de la maquette
```
