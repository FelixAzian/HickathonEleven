# Graphiques 1 et 3 : propositions et statut

Chaque proposition a été calculée sur nos données.
- **Version finale** : à mettre dans le rapport et la vidéo.
- **À explorer** : un signal existe, mais ce n'est pas assez solide pour un titre.
- **À abandonner** : on laisse tomber.

Tous ces résultats sont **exploratoires** : ils ne figuraient pas dans le pré-enregistrement. Les thèmes viennent du dictionnaire de l'équipe (`10_themes.py`), dont la précision n'est pas encore vérifiée : le fichier d'annotation est `data/theme_audit.xlsx`.

## Graphique 1 : quels sujets provoquent des émotions ?

| | Proposition | Résultat | Statut |
|---|---|---|---|
| 1A | **Carte émotionnelle** : une bulle par thème, valence × arousal, en écart au discours moyen de chaque parlement | Le classement est le même d'un parlement à l'autre (corrélation de rang de 0,55 à 0,96). Immigration, finances publiques et international sont négatifs dans les 4 parlements. **Mais le contrôle lexical échoue** : sans les mots du thème, le classement disparaît aux Communes (ρ = −0,03) et faiblit au Congrès (ρ = 0,56). Aux Communes, l'immigration passe de −0,35 à +0,22. | **À abandonner** comme titre. On peut la garder en annexe, pour dire que le lexique mesure surtout le vocabulaire propre à chaque sujet. |
| 1B | **Flèches d'évolution** : début contre fin de période | Trop de cases vides (moins de 200 discours par thème et par période au Sénat, aux Communes et au Congrès), et des variations sans cohérence entre parlements. | **À abandonner** |
| 1C | **Chahut à l'Assemblée** : part des discours suivis d'exclamations ou de protestations, par thème | C'est une mesure du comportement en séance, indépendante du lexique (1 910 discours chahutés sur 135 519). Institutions & démocratie : ×1,56 [1,21 ; 1,91]. Retraites : ×1,27. Économie : ×1,24 [1,06 ; 1,42]. À l'inverse, santé ×0,46, climat ×0,55 et numérique ×0,35 sont nettement sous la moyenne. | **Version finale** (sous réserve de l'audit de précision des thèmes) |
| 1D | **Score de tension de Lou** (ACP contrainte sur 6 variables) | Validé discours par discours par le chahut : le taux de chahut passe de 0,95 % à 1,77 % du quintile le plus calme au plus tendu, et la hausse est régulière. Mais par thème, il reproduit le biais du vocabulaire, puisqu'il repose sur la valence et l'activation : international 1ᵉʳ, retraites 10ᵉ. | **Version finale** comme validation (une phrase et un chiffre). **Pas** pour classer les thèmes. |
| **1 final** | **Graphique de pente : vocabulaire contre chahut** (`figures/13_graph1_slope.png`) | Les deux classements se contredisent. Retraites : 10ᵉ par le vocabulaire, 2ᵉ par le chahut. Économie : 9ᵉ → 3ᵉ. International : 1ᵉʳ → 6ᵉ. Santé : 3ᵉ → 9ᵉ. | **Version finale** |

**Message du graphique 1 :** *les sujets qui font réagir l'hémicycle sont les conflits de répartition et de règles du jeu (institutions, retraites, économie), pas les sujets au vocabulaire le plus sombre (guerre, immigration, santé).*

Limite : le chahut n'existe qu'à l'Assemblée. C'est le seul compte rendu qui transcrit les réactions de la salle.

## Graphique 3 : presse, citoyens et parlement, comment on en parle

| | Proposition | Résultat | Statut |
|---|---|---|---|
| 3A | **Miroir** : la presse et le parlement classent-ils les sujets de la même façon (ton GDELT contre valence) ? | Oui en partie : corrélation de rang de +0,59 (p = 0,012, n = 17 couples sujet × parlement). La santé est moins négative au parlement que dans la presse dans les 4 parlements. Mais les deux mesures sont lexicales, donc l'accord peut venir du vocabulaire commun. | **À explorer** (annexe) |
| 3B | **Pics d'attention** : les 10 % de mois les plus suivis contre les autres, à l'intérieur de chaque sujet et parlement. Placebo : 500 décalages de la série dans le temps. | Pendant les pics de presse, **la part du sujet grimpe de +0,98 écart-type** (aucun placebo ne fait aussi bien). Pendant les pics de recherches des citoyens, +0,30 (p = 0,006). **Le ton ne bouge pas de façon significative** : intensité −0,14, valence −0,29, toutes deux dans la bande placebo. | **Version finale** (`figures/13_graph3_peaks.png`) |
| 3C | **Effet de l'attention publique sur la valence**, avec un mois de décalage (même modèle que H2/H3) | Après un mois de forte attention de la presse, la valence parlementaire est plus négative : β = −0,25 écart-type, p = 0,056. Aucune des 200 permutations placebo n'atteint cet effet. Ton de la presse → valence : rien (p = 0,41). Citoyens → valence : β = −0,07, p = 0,03, mais le placebo ne l'exclut pas (p = 0,25). | **À explorer**. C'est une piste : « l'attention rend le ton plus négatif ». Mais elle n'est pas pré-enregistrée, est à la limite du seuil, et peut venir du vocabulaire des crises. |
| 3D | **Chahut pendant les pics de presse** (Assemblée) | Seulement 2 sujets utilisables et environ 5 mois de pic chacun. Les taux obtenus sont incohérents avec ceux du graphique 1, donc le calcul est à vérifier. | **À abandonner** |

**Message du graphique 3 :** *quand le public s'emballe, le parlement en parle plus, pas plus fort.* C'est cohérent avec H2/H3 : la presse agit sur l'agenda, pas sur le ton. La piste 3C (un ton un peu plus négatif après les pics de presse) peut être mentionnée en une phrase, comme piste.

## Fichiers
| Fichier | Contenu |
|---|---|
| `figures/13_graph1_slope.png`, `figures/13_graph3_peaks.png` | les deux figures proposées |
| `figures/11_map.png`, `figures/11_chahut.png` | carte émotionnelle et chahut seul |
| `data/check_11.txt`, `data/check_12.txt` | tous les chiffres (dérivés des données du concours, ne pas diffuser) |
| `10_themes.py`, `10b_tension.py`, `10c_audit_themes.py`, `11_emotion_map.py`, `12_public_howto.py`, `13_final_figs.py` | scripts, dans l'ordre d'exécution |
