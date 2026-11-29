# Passage de relais : prediction Valence et Arousal

Ce dossier contient nos scripts, tests utiles et comptes rendus. Il ne modifie
pas le pipeline partage a la racine du depot. Les gros jeux de donnees externes
et les CSV intermediaires restent locaux et sont ignores par Git. Les deux
soumissions de reference Valence sont conservees ici :

- [v7](outputs/calibration_v7/submission_calibrated_v7.csv), CCC public Valence
  affiche : **0,51** ;
- [v8](outputs/valence_signal_study/submission_valence_signal_v8.csv), candidat
  avec un signal de texte anglais supplementaire. Un essai ulterieur a apporte
  environ +0,01 d'apres le retour de l'equipe, mais le score exact attribuable
  a ce fichier n'est pas documente ici.

**Attention :** les deux CSV portent aussi une colonne Arousal parce que le
format de soumission l'exige. Ce n'est pas le modele Arousal du collegue (score
annonce de 0,56), dont nous n'avons ni le code ni le fichier. Ne pas soumettre
ces colonnes Arousal a sa place. V8 laisse la colonne Arousal de v7 inchangee.

## Ce que mesurent les resultats

Le leaderboard donne un CCC sur un sous-ensemble cache, affiche a deux
decimales. Les scores sur EmoBank et les extraits parlementaires canadiens
sont des diagnostics sur **d'autres cibles** ; ils ne prouvent pas une
amelioration du score officiel. Les cibles du concours s'appellent
`valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean`, mais ni la
definition des chunks, ni leurs poids, ni l'origine humaine ou automatique des
notes ne sont confirmes. `x_test_final.csv` contient bien `clean_text` ; le
texte test est accessible, pas les cibles cachees.

## Essais sur la valence

| Piste | Resultat observe | Pourquoi on ne la retient pas comme prochaine solution |
| --- | --- | --- |
| NRC lexical seul et regles de supervision faible : moyenne, quantiles, negation, intensificateurs | CCC public initial environ 0,27 ; v2 0,28 | Pseudo-labels derives du meme lexique ; le controle interne mesure leur reproduction, pas la vraie cible. Voir [audit v1](outputs/weak_supervision_v1/audit.json). |
| Modele de texte entraine de zero sur EmoBank et extraits canadiens, puis melange prudent avec NRC (v3) | CCC public **0,32** ; premiere vraie amelioration de classement | Le transfert reste limite par le decalage entre annotations humaines externes et cible cachee. Voir [v3](outputs/domain_transfer/analysis.md). |
| Part accrue du modele externe (v5) | CCC public **0,29** contre 0,32 pour v3 | Les classements changent sans ameliorer la cible ; la validation externe a ete trompeuse. Voir [audit des scores](outputs/public_score_audit/analysis.md). |
| Correction lexicale multi-mots (v6) | Pas de preuve independante de gain ; non retenue | La correction repose encore sur NRC et ne cree pas une supervision compatible. Voir [analyse v6](outputs/mwe_v6/analysis.md). |
| Calibration affine des moyennes et ecarts-types (v7) | CCC public **0,51** ; correlation avec le classement v3 pratiquement 1 | **A conserver**. Le bond vient surtout d'une meilleure echelle, pas d'un nouveau signal. Voir [analyse v7](outputs/calibration_v7/analysis.md). |
| Features de contexte, moments NRC, indices politiques, chunks de phrases, modele texte + numerique (v8) | Gain externe sur l'anglais et candidat de reference ; francais non modifie | **A conserver** comme signal complementaire prudent. Les gains externes ne se transportent pas automatiquement au concours. Voir [analyse v8](outputs/valence_signal_study/analysis.md). |
| Chunking fixe, par phrase ou semantique ; poids uniformes, mots/tokens, caracteres, couverture ou intensite | Le meilleur chunking semantique n'a pas battu le texte entier de facon robuste sur les pseudo-documents independants | Les cibles de test etaient construites ; elles ne revelent pas la recette des organisateurs. Voir [hypothese de chunks](outputs/chunk_hypothesis/analysis.md) et [recherche semantique](outputs/semantic_chunk_search/analysis.md). |
| Surrogate de documents synthetiques, moments d'ordre superieur, longueur | Reproduit une cible artificielle, mais pas de gain Valence robuste face au proxy v8 sur les annotations parlementaires | Decalage de cible et d'extracteur. Voir [etude du mecanisme](outputs/valence_mechanism_study/analysis.md). |
| Adaptation non supervisee : CORAL, ratios de densite, adversarial, autoencodeur, masquage, auto-entrainement | Aucun gain robuste sur validation parlementaire independante | Les domaines restent distinguables et l'adaptation ne cree pas les labels manquants. Meme [rapport](outputs/valence_mechanism_study/analysis.md). |
| Distillation professeur texte+features vers eleve numerique, pertes MSE et rang | Petit gain Pearson sur donnees canadiennes, mais CCC non ameliore de facon fiable | Une grande partie du signal texte n'est pas recouvrable dans les 22 features reproduites approximativement. Voir [distillation et multivue](outputs/valence_multiview_study/analysis.md). |
| CCA, PLS, contraste multivue, reconstruction et imputation des features privees | Pas de gain CCC fiable de l'eleve ; l'imputation inter-domaines peut nuire | Une fonction des features partagees ne recree pas l'information perdue. Meme rapport. |
| Specialistes courts/longs, correction residuelle, repli sur francais/italien | Gains inconstants ou non deployables avec les seules features disponibles | Ne pas selectionner encore sur les memes dates canadiennes ni sur le leaderboard public. Voir [v8](outputs/valence_signal_study/analysis.md) et [mecanisme](outputs/valence_mechanism_study/analysis.md). |

La validation par dates canadiens montre notamment que le professeur texte
et numerique peut etre meilleur que l'eleve numerique, surtout en francais,
mais les informations utiles du texte ne sont pas reproduites exactement dans
les colonnes du concours. **Seulement 22 des 214 colonnes** sont aujourd'hui
*approximativement* reconstructibles sur les corpus etiquetes externes. La
comparaison avec les colonnes NRC officielles montre deja des ecarts ; ne pas
dire que ces 22 colonnes sont exactes. Les 50 coordonnees GloVe fournies
peuvent contenir de l'information complementaire, mais leur checkpoint exact
et le droit de l'utiliser pour reproduire les features manquent. Voir
[l'audit exhaustif des 192 exclusions](outputs/feature_compatibility_audit/feasibility.md).

## Essais sur l'arousal

| Piste | CCC public Arousal | Ce qu'on a appris |
| --- | ---: | --- |
| Regles NRC et supervision faible v1/v2 | Environ **0,12** | Le score de pseudo-labels n'est pas le CCC reel ; le signal d'activation lexical est faible. |
| Melange prudent avec modele parlementaire v3 | **0,14** | Petit gain, a conserver comme reference interne de nos essais. |
| Projection / recalage de la prediction v4 | **0,14** | Pas de gain clair ; recalibrer seul ne repare pas le classement. |
| Part externe plus forte v5 | **0,01** | Fort echec : correlation v3-v5 de 0,338 seulement, et signal NRC francais presque efface. Voir [audit](outputs/public_score_audit/analysis.md). |
| Chunks fixes, phrases, transitions semantiques ; differents poids | Pas de gain officiel demontre | Le meilleur essai sur pseudo-documents ne depasse pas la prediction du texte entier ; les poids en tokens ne sont pas universellement meilleurs. Voir [analyses](outputs/chunk_hypothesis/analysis.md). |
| Lexique VAD portable, indices contextuels et transfert | Diagnostics externes seulement | Une meilleure correlation avec des annotations canadiennes ne garantit pas le CCC sur la cible cachee. Voir [sonde VAD](outputs/portable_vad_probe/metrics.json). |

Le modele Arousal du collegue, annonce a **0,56**, est exterieur a ce dossier.
Il faut recuperer sa methode et comparer les predictions par ID avant un
eventuel assemblage, sans ecraser ses resultats par nos colonnes Arousal.

## Priorites utiles maintenant

1. Obtenir la definition officielle des cibles, du decoupage, des poids et de
   la source des annotations. La [demande technique](outputs/feature_compatibility_audit/organizer_request.md)
   est deja preparee.
2. Obtenir l'extracteur des 214 features, surtout traduction, tokenisation,
   listes de marqueurs et GloVe exact, puis verifier quelques paires
   texte/features avec le [protocole](outputs/feature_compatibility_audit/verification_protocol.md).
3. Trouver une validation etiquetee **avec la meme definition de cible**.
   HanDeSeT et ParlaSent sont des taches auxiliaires possibles, pas des labels
   continus Valence equivalents ; voir [supervision independante](outputs/feature_compatibility_audit/independent_supervision.md).
4. Comparer toute nouvelle idee a v7/v8 sur des groupes de dates/debats non vus.
   Ne pas utiliser le leaderboard public comme jeu de validation repete.

Le reglement interdit les modeles pre-entraines et la reconstitution des
cibles retenues. Les corpus externes et l'execution locale ont ete autorises
par l'equipe, mais cela ne vaut pas autorisation d'utiliser un checkpoint GloVe
externe ou un modele Hugging Face.

## Executer et verifier

Depuis la racine du depot :

```sh
.venv/bin/python -m unittest discover -s felix_work/tests -v
.venv/bin/python -m felix_work.scripts.calibrate_v3 --help
.venv/bin/python -m felix_work.scripts.make_valence_signal_submission --help
```

La generation de v7 requiert la sortie v3, elle-meme reproductible avec les
donnees ignorees et le lexique NRC local. La generation de v8 requiert v7,
le rapport de validation v8, les donnees et le lexique local. Ne pas relancer
une generation sur les dossiers de reference : utiliser un nouveau repertoire
de sortie. Les CSV v7/v8 enregistres sont les artefacts a comparer.
