# Pitch de 3 minutes : fil rouge et texte

**Fil rouge :** *Qu'est-ce qui fait monter le ton au parlement, et l'IA peut-elle nous aider à le voir, voire le change-t-elle ?*
Ordre : la mesure (ACP), puis les sujets (G1), les événements (G2), la mémoire (G3), l'IA (G4), et la conclusion avec l'observatoire.

Le texte fait environ 430 mots, soit 3 minutes à un débit calme. Les temps sont indicatifs.

---

## 0. Accroche (0:00 – 0:15)
**À l'écran :** titre et une phrase.

> Parliament is where democracy argues. So our question is simple: **what makes parliaments heated, and is AI changing it?** To answer it, we analysed **717,000 speeches** from the French Assemblée and Sénat, the UK Commons and the US Congress, over up to thirty years.

## 1. La mesure : l'Anger Score (0:15 – 0:40)
**À l'écran :** cercle de corrélation V3 (figure de droite de la PCA de Lou).

> No one labelled anger in these speeches, so we built a score. Starting from emotional features of each speech, we looked for the direction that captures the most variation **while staying anchored to a clear meaning**: intense negativity and high arousal on one side, positive valence on the other. That is our Anger Score, a lexical measure of political tension. And it matches real reactions: in the Assemblée, the tensest speeches are **twice as often followed by protests in the chamber**.

*Notes :*
- Ne pas dire « IA qui détecte la colère ». C'est un score non supervisé, une mesure de tension, pas une probabilité de colère.
- Validation par le chahut, avec le score V3 : 0,93 % de discours chahutés dans le quintile le plus calme, contre 1,83 % dans le plus tendu, et la hausse est régulière d'un quintile à l'autre.

## 2. Graphique 1 : les sujets (0:40 – 1:10)
**À l'écran :** `13_graph1_pitch.png`.

> First question: what makes debates tense? Two topics stand out **in every country**: foreign affairs and defence, and immigration. And the topic matters far more than the country: **three quarters of the differences in tension come from the topic, only 16% from the parliament**. One exception: the US Congress is the tensest of the three countries **on every single topic**.

## 3. Graphique 2 : les événements (1:10 – 1:40)
**À l'écran :** graphique de Lou *« Parliamentary anger around major political events »*.

> Second: do shocks make parliaments angrier? Not systematically. **Covid** raised tension in France, immediately and for months. **Cambridge Analytica** raised it in the UK and France, but not in the US. **Brexit**, surprisingly, did not raise tension in the Commons. Events change the tone case by case, not by default.

*Notes :* bien dire « case studies ». Ce sont des associations descriptives, sans correction pour la multiplicité des tests, et non des effets causaux.

## 4. Graphique 3 : la mémoire (1:40 – 2:10)
**À l'écran :** `16_graph3_pitch.png`.

> Third: after a news peak, who keeps talking about it? We followed 17 major press peaks in France and the US. Parliament reacts **at the same time** as the press and citizens, but it **does not keep the topic alive**: its attention halves in about **two months**, as fast as the news cycle. Parliament follows the pace of the news. So what happens when AI speeds that pace up even more?

*Notes :* dire « as fast as », pas « faster ». C'est une transition vers l'IA, pas un résultat sur l'IA.

## 5. Graphique 4 : l'IA (2:10 – 2:40)
**À l'écran :** graphique de Lou *« French Senate – Mean Anger Score »*, sur l'agriculture.

> Last: is generative AI already changing how MPs speak? We took a topic that keeps coming back, **agriculture in the French Senate**. After ChatGPT, we see **no break** in tension: it rises with the **farm protests of 2014 and 2024**, not with AI. In 2025 agriculture takes up more speaking time than ever, yet the tone is calmer: **how much we talk and how tense we talk are two different things**.

*Notes :*
- Ne pas conclure « AI has no effect ». On ne mesure pas l'usage de l'IA par les élus, et ce n'est qu'un seul sujet dans une seule chambre.
- À dire plutôt : « no visible break ».

## 6. Conclusion : l'observatoire (2:40 – 3:00)
**À l'écran :** la page web interactive.

> To sum up: topics set the tension, events shift it case by case, attention fades within months, and so far AI has not visibly changed the tone. Our web page turns this into an **open observatory**: pick a topic, a parliament or an event, and see how democracy talks. That is what we think AI is for here: **not replacing debate, but helping citizens watch it**.

---

## Tableau de passage (qui parle, quel visuel)
| Temps | Partie | Visuel | Qui présente |
|---|---|---|---|
| 0:00 | Accroche | titre | |
| 0:15 | La mesure | cercle V3 (Lou) | Lou |
| 0:40 | Sujets | `13_graph1_pitch.png` | |
| 1:10 | Événements | anger around events (Lou) | Lou |
| 1:40 | Mémoire | `16_graph3_pitch.png` | |
| 2:10 | IA | Sénat agriculture (Lou) | Lou |
| 2:40 | Conclusion | page web | |

## Score utilisé
Les 4 graphiques utilisent le même score : le **V3 de Lou**, appliqué avec son modèle gelé (`aligned_models.joblib`, sans réentraînement).
- **Graphique 1 :** 75 % des écarts viennent du sujet, 16 % du parlement. Le Congrès est le plus tendu des 3 pays sur les 10 sujets sur 10.
- **Comparaison avec le V1 :** corrélation de 0,96 avec le V1 recalculé ; mêmes deux sujets en tête, et 80 % / 12 % avec le V1.

## Questions probables du jury (réponses courtes)
- **« Is this really anger? »** It is a lexical tension index, not validated by human labels. But it lines up with real protests in the chamber.
- **« Can you compare countries? »** We compare each topic with the average speech of the same parliament, never raw levels across languages.
- **« Did you prove AI has no effect? »** No. We see no visible break in one long-running debate, and we cannot observe who uses AI to write speeches.
- **« Causality? »** None claimed. These are descriptive associations, checked against placebos where possible.
