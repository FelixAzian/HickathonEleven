# Pitch, graphique 1 : « Two topics raise the tension in every parliament »

Figure : `topics/figures/13_graph1_pitch.png`. Données de la page web : `topics/viz/graph1_topics.json`.

## Ce qu'il faut dire (30 à 40 secondes, en anglais)

> **[Accroche]** Which topics make parliaments tense? We scored the political tension of 717,000 speeches in four parliaments: the French Assemblée and Sénat, the UK Commons and the US Congress.
>
> **[Lecture du graphique]** Each line is a topic, each symbol a country. Zero is the average speech of that same parliament: to the right, speeches on the topic are more tense than usual.
>
> **[Message 1]** Two topics stand out everywhere: foreign affairs and defence, and immigration and asylum. In France, in the UK and in the US, speeches on these topics are clearly more tense than average, by about half to one standard deviation.
>
> **[Message 2]** The topic matters more than the country: 80% of the differences in tension come from the topic, only 12% from the parliament.
>
> **[Message 3]** And the US Congress is the most tense of the three countries on every single topic, ten out of ten.

## Les chiffres à retenir
| Chiffre | Ce qu'il veut dire |
|---|---|
| **717 365 discours**, 4 parlements, 3 pays | la base de l'analyse |
| **80 % / 12 %** | part des écarts de tension expliquée par le sujet, puis par le parlement |
| **+0,67 / +0,63 / +0,83 écart-type** | Foreign affairs & defence, en France / au Royaume-Uni / aux États-Unis |
| **+0,46 / +0,50 / +0,97 écart-type** | Immigration & asylum, en France / au Royaume-Uni / aux États-Unis |
| **10 sujets sur 10** | le Congrès est le plus tendu des 3 pays sur chaque sujet |
| **−0,03 à −0,07 écart-type** | Pensions & welfare : le sujet le plus calme, partout |

## Comment on l'a mesuré (une phrase si on vous le demande)
- **La tension** est le score de l'équipe, construit par Lou : une ACP contrainte sur la valence, l'activation, la négativité intense, la confrontation et la coopération. Il combine des variables lexicales du jeu de données.
- **Il a été validé sur les réactions réelles de l'hémicycle.** À l'Assemblée, les discours les plus tendus selon le score sont presque **deux fois plus souvent suivis d'exclamations ou de protestations** que les plus calmes (1,77 % contre 0,95 %).
- **Les sujets** viennent du dictionnaire de l'équipe : 10 thèmes d'environ 50 termes, en français et en anglais. Un discours est attribué à un thème s'il contient au moins 2 termes, dont un non ambigu.

## Ce qu'il ne faut pas dire
- ❌ « Immigration makes MPs angry. » Le score mesure le ton des discours, pas la colère des élus, et le lien n'est pas causal.
  - ✅ À dire plutôt : *« Speeches on immigration are more tense. »*
- ❌ « The US Congress is angrier. »
  - ✅ À dire plutôt : *« The US Congress is the most tense on every topic »*, relativement à son propre discours moyen et avec le même score pour les trois pays.
- ❌ Comparer les niveaux bruts entre pays. On compare toujours chaque sujet au discours moyen de **son** parlement.

## Questions probables et réponses
**« Isn't it just the vocabulary? War and deportation are negative words. »**
Partly, yes, and we checked it. When we remove each topic's own keywords, the gap between topics shrinks. So part of the tension comes from the vocabulary of the topic itself. But the score still predicts real reactions in the chamber (exclamations, protests) at the speech level.

**« Do the topics that sound tense also make the chamber react? »**
Not always. In the Assemblée, the topics that trigger the most exclamations and protests are institutions (×1.56 the average rate), pensions (×1.27) and the economy (×1.24): conflicts over who gets what and over the rules of the game, more than the topics with the darkest vocabulary. C'est une bonne réponse pour montrer l'esprit critique de l'équipe (graphique d'annexe : `13_graph1_slope.png`).

**« How reliable is the topic detection? »**
It is keyword-based, with a rule that excludes ambiguous terms used alone. We did not have time to hand-check the new dictionary. A hand audit of our earlier, similar dictionary gave at least 80% precision on all English topics we checked.

**« Why is the US so tense? »**
The data do not say why. It is consistent with the strong rise in tension we measured in the Congress since the 1990s (+6.7 % in emotional intensity) and with the literature on US polarisation. Ne pas aller plus loin que ça.

## Transition vers le graphique 2
> *So topics set the baseline. But what happens when an event hits one of these topics?* → études d'événements de Lou.
