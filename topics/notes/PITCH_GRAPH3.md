# Pitch, graphique 3 : « Parliament forgets a topic as fast as the news cycle »

Figure : `topics/figures/16_graph3_pitch.png` (version détaillée avec intervalles : `16_memory.png`).
Données de la page web : `topics/viz/graph3_memory.json`.

## Ce qu'il faut dire (30 à 40 secondes, en anglais)

> **[Question]** Elected assemblies are supposed to take the time the news cycle does not. So we asked: after a news peak on a topic, who keeps talking about it, and who forgets?
>
> **[Lecture du graphique]** We took the 17 biggest press peaks on our topics in France and the US since 2017, and followed three actors: the press, citizens through Google searches, and parliament through the share of speeches on the topic. Zero is the usual level, one is each actor's own peak.
>
> **[Message 1]** Parliament rises at the same time as the press and citizens. It is not late.
>
> **[Message 2]** But it does not keep the topic alive either. Its attention halves in about two months, as fast as or faster than the press and citizens. Three to four months after the peak, parliament is back to its usual level, like the press.
>
> **[Ouverture IA]** Parliament already lives at the pace of the news. As generative AI speeds up the news cycle even more, this raises a question for democracy: who will keep long-term issues on the agenda? Which brings us to our last question: is AI already changing how MPs speak? → graphique 4 (Lou).

## Les chiffres à retenir
| Chiffre | Ce qu'il veut dire |
|---|---|
| **17 pics de presse**, France et États-Unis, 2017-2024 | les événements suivis (GDELT, pics à plus de 1,5 écart-type, espacés d'au moins un an) |
| **Demi-vie : parlement ≈ 2 mois, presse ≈ 3,4, citoyens ≈ 3,1** | nombre de mois après son propre pic pour que l'attention retombe de moitié |
| **Médiane : 2 mois pour les trois** | sur un pic typique, tout le monde oublie au même rythme |
| **3 à 4 mois** | délai au bout duquel la presse et le parlement reviennent à leur niveau habituel. Les citoyens gardent un léger reste d'intérêt (environ 0,2 sur l'échelle de 0 à 1, intervalle compatible avec 0). |

## Comment on l'a mesuré (une phrase si on vous le demande)
- **Presse :** volume d'articles sur le sujet dans le pays (GDELT, gratuit).
- **Citoyens :** recherches Google Trends sur le sujet (exports manuels).
- **Parlement :** part des discours du mois qui portent sur le sujet.
- **Traitement identique pour les trois :**
  - lissage sur 3 mois ;
  - remise à l'échelle par événement (0 = niveau habituel, 1 = pic) ;
  - demi-vie = nombre de mois pour redescendre sous la moitié du pic.

## Ce qu'il ne faut pas dire
- ❌ « Parliament forgets faster than the press. » L'écart va dans ce sens dans toutes nos variantes, mais il est à la limite de la significativité.
  - ✅ À dire plutôt : *« at least as fast »* ou *« as fast as »*.
- ❌ « Parliament stops working on the topic. » On mesure le temps de parole en séance, pas le travail législatif : une loi peut continuer à avancer en commission.
- ❌ « AI makes parliament forget faster. » On n'a rien mesuré sur l'IA ici. C'est une question ouverte, pas un résultat.

## Questions probables et réponses
**« Isn't parliament's curve just noisier? »**
We checked. Monthly parliamentary data are noisier, which could make a peak look sharper. With a stricter definition of the peak (fixed months, not the maximum), parliament is still never slower than the press.

**« Why only France and the US? »**
Our press data start in 2017 and the UK Commons data stop in 2019, so there is no complete window around UK peaks.

**« Only 17 events? »**
Yes, it is a small sample, so we show it as an exploratory result. But the direction is the same in every variant we tried, with between 17 and 22 events.

**« What does it mean for democracy? »**
Parliament reflects public attention but does not extend it. Long-term topics need other mechanisms to stay on the agenda: committees, legislative calendars, citizen petitions.

## Limites (pour le rapport)
- Exploratoire, non pré-enregistré.
- Petit échantillon (17 pics, 10 couples sujet × pays), intervalles larges.
- Ce sont nos 7 anciens sujets, pas les 10 thèmes de l'équipe, car GDELT et Google Trends ont été téléchargés pour ces sujets-là. Les sujets français mal détectés (climat, Europe, sécurité) sont exclus.
