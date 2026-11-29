# Demande technique aux organisateurs

**Objet : clarification du calcul des variables et de la cible Valence**

Bonjour,

Nous cherchons a reproduire les variables fournies sur des textes externes
annotes independamment, sans utiliser les donnees de test ni chercher a
reconstituer les cibles cachees. Le dictionnaire donne les formules generales,
mais il manque plusieurs elements pour obtenir des valeurs numeriquement
compatibles. Pourriez-vous preciser ou fournir les points suivants ?

1. **Extracteur de variables.** Le code ou une specification versionnee du
   nettoyage, de la segmentation en phrases et mots, des listes de mots
   indicateurs (`native_*`, `en_*`, `ctx_*`), des fenetres de negation et
   d'intensification, ainsi que l'ordre d'application des etapes. Quelle est
   la source exacte du texte anglais pour les discours francais (traduction,
   version et normalisation) ? Existe-t-il des transformateurs ajustes sur
   l'entrainement qui seraient necessaires a certaines colonnes effectivement
   fournies ?
2. **NRC VAD.** Quelle version exacte du lexique est utilisee (nous disposons
   de NRC VAD v2.1), quel fichier et, idealement, quelle empreinte SHA-256 ?
   Comment sont geres la casse, les contractions, les formes flechies, les
   mots absents, les repetitions, les valeurs par defaut, les quantiles et
   l'ecart-type (population ou echantillon) ?
3. **GloVe.** Quel fichier de vecteurs 50D exact (corpus, edition et empreinte),
   quel vocabulaire, quelle tokenisation et quelle regle de moyenne/OOV/zero ?
   L'article 7 du reglement interdit les modeles pre-entraines. Cette
   interdiction couvre-t-elle aussi l'utilisation du **meme** jeu de vecteurs
   fourni ou utilise par vos soins, uniquement pour reproduire sur des textes
   externes les 50 variables deja presentes dans le jeu du concours ? Sans
   autorisation explicite, nous ne le ferons pas.
4. **Echantillon de controle.** Serait-il possible d'obtenir quelques textes
   exemples et leurs 214 valeurs numeriques, **independants de l'ensemble de
   test et des donnees reservees a l'evaluation**, avec si possible les
   versions avant/apres nettoyage et traduction ? Des exemples courts et
   longs, francais et anglais, avec/sans mots NRC, negation et ponctuation,
   permettraient de verifier les familles de variables sans chercher a
   identifier des lignes de test. Aucune etiquette cible n'est necessaire
   pour ce controle.
5. **Cible.** Que mesure exactement `valence_chunks_weighted_mean` ? Les
   valeurs des chunks proviennent-elles d'annotations humaines ou d'un
   algorithme ? Quelle est l'unite de segmentation, la taille ou regle des
   chunks, le chevauchement eventuel, la ponderation, le traitement des
   chunks vides et l'echelle finale ? Les variables du tableau sont-elles
   calculees avant ou apres cette segmentation ?
6. **Perimetre autorise.** Pouvez-vous confirmer que des corpus externes
   d'annotations humaines, tels que HanDeSeT (Mendeley) et ParlaSent
   (depot original CLARIN), peuvent etre utilises pour entrainer **de zero**
   un modele, sans appariement avec les lignes du concours ? Nous n'utiliserons
   ni modele pre-entraine, ni Hugging Face, ni scraping, ni donnees externes
   pour enrichir des personnes identifiables du jeu du concours.

Une reponse partielle, notamment sur l'extracteur, le lexique et le mecanisme
de la cible, nous aiderait deja beaucoup. Merci d'avance.

---

Notes internes : la table actuelle comporte 214 colonnes numeriques. Notre
extracteur externe n'en approche que 22, sans egalite exacte etablie ;
192 sont classees dans [`excluded_features.csv`](excluded_features.csv).
L'echantillon demande ne doit contenir ni ligne de test ni cible cachee.
