Parliamentary Anger Score — méthodologie et guide de reproduction

Projet Hi!ckathon — IA et démocratie. Analyse du registre émotionnel des discours parlementaires, de ses variations autour d'événements politiques et de son évolution temporelle.

1. Objectif
Construire un indice lexical de tension politique (Anger Score, version V3), à partir de caractéristiques émotionnelles existantes, puis comparer les trajectoires des parlements de différents pays. Le score est non supervisé : il ne représente ni une probabilité de colère, ni une annotation humaine, ni une mesure directe de l'utilisation de l'IA générative.

Le principe est de conserver une définition émotionnelle stable tout en exploitant davantage d'information statistique que les six variables initiales.
2. Données et architecture
- data/x_train_final.csv : discours français, britanniques et américains, avec date, source, clean_text et les features numériques.
- data/x_Italia.csv : corpus italien supplémentaire (adapter le chemin si le fichier s'appelle x.Italia.csv).
- Sources : assemblee, senat, uk_commons, us_congress, italy. La France agrège les deux chambres françaises.
- Les modèles sont ajustés sur le corpus initial FR/UK/USA ; l'Italie est ajoutée au moment de l'application du modèle, sans réentraînement.
```mermaid
flowchart TD
    A[Speech features] --> B[Exploratory analysis]
    A --> C[score.py: baseline V1]
    C --> D[score_aligned_pca.py: V2 and V3]
    C --> E[score_audit.py]
    D --> F[compare.py: robustness and validation]
    D --> G[plot_v3_pca.py: correlation circles]
    F --> H[event_study_v3.py]
    A --> I[event_study_v3_filtered.py]
    D --> I
    B --> I
    I --> J[event_study_v3_ci.py]
    D --> K[agriculture_v3.py: longitudinal study]
    F --> L[political_public_analysis.py]
```
La faisabilité temporelle (faisabilité.py) et les premières analyses feature par feature (reg_temp.py) constituent des explorations complémentaires.
3. Construction mathématique de l'Anger Score
3.1. Six variables de départ (score.py)
Feature	Signification	Signe imposé à V1
nrc_V_mean	Valence moyenne	−
nrc_A_mean	Activation émotionnelle moyenne	+
nrc_D_mean	Dominance moyenne	0
ctx_negative_high_arousal_fraction	Négativité associée à une forte activation	+
en_confrontation_density	Densité de confrontation	+
en_cooperation_density	Densité de coopération	−


Le score repose sur l'idée qu'un registre négatif, intense et conflictuel est compatible avec la colère et la tension politique. D'autres émotions négatives intenses peuvent néanmoins produire des valeurs similaires.
3.2. Séparation temporelle et standardisation
Les lignes sans date valide, source reconnue ou feature de base complète sont exclues. Par défaut, la date de coupure correspond au quantile 70 % des dates du corpus valide. Les discours strictement antérieurs forment la référence ; les autres constituent la validation temporelle. L'option --cutoff permet d'imposer une date.

Chaque variable est standardisée à l'aide des paramètres estimés sur la référence uniquement :

\(x_{ij}=\frac{f_{ij}-\mu_{j,ref}}{\sigma_{j,ref}}.\)

Les mêmes paramètres sont appliqués à la validation. Il ne faut pas recalculer une standardisation par année si l'on souhaite conserver une échelle temporelle fixe.
3.3. Composite, ACP classique et V1
Le composite initial utilise les signes précédents, avec cinq poids actifs de valeur absolue 1/5 :

\(s_{comp}=(-x_V+x_A+x_N+x_{conf}-x_{coop})/5.\)

L'ACP classique maximise la variance projetée sur un axe de norme 1. Elle n'impose cependant aucune interprétation émotionnelle aux coefficients. Le signe global d'un axe classique est arbitraire.

Pour V1, on introduit des contraintes de signe :

\(w_1=\arg\max_{\|w\|_2=1} w^T\Sigma w\)

avec $w_V\leq 0$, $w_A\geq0$, $w_D=0$, $w_N\geq0$, $w_{conf}\geq0$, $w_{coop}\leq0$.

L'optimisation numérique utilise SLSQP et plusieurs initialisations. Elle fournit la meilleure solution admissible trouvée, sans certificat d'optimalité globale. Le modèle et les normalisations sont sauvegardés dans results/scores_constrained/score_model.joblib.
3.4. Extension vers V2 et V3 (score_aligned_pca.py)
Le script considère les familles nrc_V_, nrc_A_, nrc_D_, ctx_, native_, en_, sauf les six features déjà incluses et les noms indiquant couverture, longueur ou compte de mots/tokens. Les features supplémentaires sont conservées si leur taux de valeurs manquantes de référence ne dépasse pas 5 % et leur écart-type de référence est non nul (seuil numérique 1e-12).

Les six features de base doivent être complètes. Pour les nouvelles features, l'imputation médiane et la standardisation utilisent exclusivement la référence. On conserve les paramètres appris de V1 pour ses six features.

On étend les poids V1 à l'espace élargi en ajoutant des zéros : $a=(w_1,0,\ldots,0)$, normalisé à norme 1. Pour la covariance de référence $C$, on résout :

\(\max_{\|w\|_2=1}w^TCw\)

avec, dans le mode scores,

\(\operatorname{Corr}(Xw,Xa)=\frac{w^TCa}{\sqrt{(w^TCw)(a^TCa)}}\geq\tau.\)
Version	Modèle sauvegardé	Contrainte
V1	constrained_pca (modèle de base)	Signes sur 6 features
V2	scores_0.9	Corrélation de référence ≥ 0,90 avec V1
V3	scores_0.95	Corrélation de référence ≥ 0,95 avec V1


Le script teste aussi un mode weights (cosinus entre vecteurs de poids), et les seuils 0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1. Le seuil 1 est traité explicitement comme l'ancre gelée. V3 utilise bien le mode scores, pas weights. Les contraintes individuelles de signe de V1 ne sont pas imposées à tous les coefficients de V3.

L'objectif est de maximiser la variance sous contrainte d'alignement, et non de maximiser une précision de classification de la colère. L'alignement de 0,95 est imposé sur la référence, pas garanti sur tout nouveau corpus.
3.5. Calcul effectif d'un score individuel
\(S_{V3}(i)=\frac{x_i^Tw_3-m_{ref}}{s_{ref}}.\)

La moyenne et l'écart-type de la projection sont estimés sur la référence. Le score peut être positif ou négatif et n'est pas borné entre 0 et 1. Zéro représente le niveau moyen de référence, non une absence de colère.

Le fichier results/aligned_pca/aligned_models.joblib contient notamment base_model, features, new_features, median, mean, std, models et cutoff. Voici l'application exacte utilisée par les scripts aval, pour un DataFrame numérique sans valeurs manquantes dans les six features de base :
import joblib
import numpy as np

m = joblib.load('results/aligned_pca/aligned_models.joblib')
base = m['base_model']
b = list(base['features'])
new = list(m['new_features'])
fit = m['models']['scores_0.95']
xb = base['scaler'].transform(df[b])
xn = ((df[new].fillna(m['median']) - m['mean']) / m['std']).to_numpy()
X = np.column_stack([xb, xn])
df['V3_original'] = (X @ fit['weights'] - fit['mean']) / fit['std']
Les fichiers joblib doivent provenir d'une source locale fiable.
4. Validation et analyses de sensibilité
score_audit.py audite V1 ; compare.py compare les trois versions et leurs variantes. Les métriques principales sont :
- Fraction de variance : $w^TCw/\operatorname{tr}(C)$, comparée dans le même espace de features.
- Pearson : accord linéaire des scores ; Spearman : accord des rangs.
- Stabilité directionnelle : produit scalaire entre le vecteur de référence et celui réajusté sur la covariance de validation (avec ancre conservée pour les versions alignées).
- Masse des poids supplémentaires : somme des carrés des coefficients des nouvelles features, différente d'une contribution à la variance.
- Diagnostics de valeurs extrêmes, de valeurs manquantes, de zéros et de couverture lexicale lorsqu'elle est disponible.
Variante dans compare.py	Principe
original	Paramètres sauvegardés
winsorized	Écrêtage aux quantiles 1 % et 99 % de référence, direction gelée, renormalisation
winsor_refit	Écrêtage, nouvelle standardisation et réajustement
without_en	Annulation des poids des features en_, renormalisation
language_z	Standardisation par langue proxy, poids gelés
institution_z	Recentrage et réduction des scores par institution
native_weights	Ajustement dans le groupe linguistique cible
transfer_weights	Application des poids ajustés dans l'autre groupe linguistique


FR/EN désigne la langue supposée à partir de l'institution, pas une détection de langue. Le transfert s'évalue dans les mêmes coordonnées de features globales. Il ne valide pas l'équivalence sémantique entre traductions, ni l'application à l'italien. La corrélation élevée avec V1 est en partie attendue du fait de la contrainte.

compare.py produit notamment results/three_scores/scored_speeches.csv avec V1_original, V2_original, V3_original et les variantes, ainsi que summary.csv, weights.csv, language_transfer.csv, agreement.csv, event_sensitivity.csv et institution_shares.csv.
5. Visualiser la construction du score
plot_v3_pca.py lit la covariance de référence et les poids V3 sauvegardés. Il ne réentraîne pas le score.

Le cercle classique projette les variables sur PC1 et PC2. Le cercle adapté fixe V3 comme premier axe et cherche un axe complémentaire $u$ maximisant $u^TCu$ sous $|u|=1$ et $u^TCw_3=0$. Les deux scores sont donc décorrélés ; l'axe complémentaire n'est pas nécessairement PC2, ni orthogonal au sens euclidien au vecteur V3.

Les coordonnées de la feature $j$ sur un axe $v$ sont :

\(r_j(v)=\frac{(Cv)_j}{\sqrt{C_{jj}\,v^TCv}}.\)

Les flèches représentent des corrélations, non les poids du modèle. La longueur au carré dans le cercle correspond à la qualité de représentation dans ce plan. Le signe du second axe reste arbitraire.

Le graphique déjà obtenu montre PC1 = 11,16 %, PC2 = 7,28 %, V3 = 4,07 % et axe complémentaire = 10,37 % de variance de référence (valeurs affichées arrondies). Le cercle V3 associe positivement négativité intense et activation et négativement plusieurs mesures de valence. Cette cohérence interne motive le choix d'un axe contraint plutôt que PC1, sans constituer une validation indépendante de la colère.
6. Études événementielles
6.1. Événements retenus
Thème	Événement	Date de référence du script
Économie / emploi	Lehman Brothers	2008-09-15
Finances publiques	Dette italienne	2011-11-12
Retraites / social	Mobilisation française	2010-10-12
Immigration / asile	Crise migratoire UE	2015-09-22
Europe / souveraineté	Brexit	2016-06-23
Climat / énergie	COP21	2015-12-12
Santé	Covid-19	2020-03-11
Institutions	Référendum italien	2016-12-04
International / défense	Crimée	2014-03-18
Numérique / information	Cambridge Analytica	2018-03-27
Institutions (bonus)	Dissolution	2024-06-09


Ces dates sont les points d'ancrage codés, non une validation historique indépendante de l'apparition de chaque crise. Le champ theme est un label de l'événement ; les scripts événementiels ne sélectionnent pas les discours portant sur ce thème.
6.2. Agrégation et recentrage
Fenêtre par défaut : 180 jours de chaque côté, découpée en 12 intervalles de 30 jours. L'événement appartient au premier intervalle post-événement. Un intervalle est valide s'il comporte au moins 100 discours par pays (20 par chambre française) et 3 journées actives. Une série exploitable exige au moins 3 intervalles pré-événement valides et un post-événement valide.

Pour le groupe $c$ et l'intervalle $k$, on calcule la moyenne des scores individuels $M_{c,k}$. La référence est la moyenne non pondérée des moyennes des intervalles pré-événement valides :

\(B_c=\frac{1}{|K_{pre}|}\sum_{k\in K_{pre}}M_{c,k},\qquad \Delta_{c,k}=M_{c,k}-B_c.\)

La réaction immédiate est $\Delta_{c,0}$ ; la réaction moyenne post est la moyenne des $\Delta_{c,k}$ valides pour $k\geq0$. Elle ne correspond pas nécessairement à six mois complets. Les intervalles manquants ne sont pas interpolés.

event_study_v3.py ajoute la France à composition institutionnelle fixe : les parts des deux chambres sont calculées sur les discours pré-événement, puis appliquées à leurs moyennes par intervalle. Si une chambre est indisponible, la moyenne fixe est manquante, sans redistribution de son poids. compare.py calcule également des comparaisons à référence temporelle appariée.
6.3. Filtrage qualitatif
event_study_v3_filtered.py recalcule V3 à partir du modèle gelé directement sur les données brutes afin d'associer scores et caractéristiques des textes sans jointure ambiguë sur la date.
Filtre	Population
all	Tous les discours dont le score est calculable
no_procedural	Texte non vide et non procédural
min20	Idem, au moins 20 mots
min50	Idem, au moins 50 mots


Un discours procédural correspond à une expression du dictionnaire PROCEDURAL de eda_explore.py et à moins de 30 mots. Un dictionnaire italien expérimental est disponible via --italian-regex. Les quatre populations sont imbriquées, non indépendantes. Le fichier common_bins_comparison.csv compare les filtres à intervalles valides identiques. Les courbes ordinaires peuvent utiliser des références différentes selon les filtres.
6.4. Intervalles de confiance (event_study_v3_ci.py)
Bootstrap par journée parlementaire, séparément dans chaque intervalle valide. Chaque réplication tire avec remise autant de journées que dans l'intervalle original. Tous les discours d'une journée tirée restent ensemble ; la moyenne reste pondérée par le nombre de discours.

Pour chaque réplication $b$, on recalcule à la fois les moyennes d'intervalle et la référence pré-événement, avec les mêmes intervalles valides que dans l'échantillon initial :

\(\Delta_{c,k}^{*(b)}=M_{c,k}^{*(b)}-B_c^{*(b)}.\)

Les quantiles 2,5 % et 97,5 % des 2 000 réplications donnent l'IC ponctuel à 95 %. Le même tirage de référence est utilisé pour les différentes différences d'une série. Par défaut, cinq journées actives sont nécessaires dans l'intervalle et dans chacun des intervalles pré de référence ; pour l'IC post agrégé, tous les intervalles post valides doivent également satisfaire ce seuil.

Les IC ne propagent pas l'incertitude de l'apprentissage de V3 et supposent des journées approximativement indépendantes. Ils ne sont ni simultanés ni corrigés pour multiplicité. La version CI ne calcule pas la France à composition fixe et ne fournit pas de test apparié entre filtres ou chambres.

Fichiers principaux : event_bins_ci.csv (estimations et IC par intervalle), event_summary_ci.csv (premier intervalle et moyenne post), figures *_filters_ci.png.
7. Étude longitudinale de l'agriculture
Attention : le fichier transmis agriculture_v3(1).py correspond à la version longitudinale avec IC, et non au premier script comparant trois manifestations sur des fenêtres courtes.

Il sélectionne le Sénat entre 2010 et 2026, applique V3 gelé, un filtre non procédural et un minimum de 20 mots. Les discours agricoles sont détectés par expressions régulières (agriculture, agriculteur, élevage, FNSEA, etc.). Les autres discours constituent un groupe de comparaison descriptif, non un groupe contrôle causal.

Trois périodes : 2010–2019, 2020–2022, 2023–2026. La date de lancement public de ChatGPT est codée au 30 novembre 2022. Les statistiques sont calculées par mois, année et période : moyenne, médiane, variance, écart-type, quantiles 5/25/75/95 %, longueur moyenne, part des discours agricoles et fréquence de dépassement du P95 agricole de 2010–2019.

Les IC annuels sur moyenne et écart-type sont calculés par bootstrap des journées (2 000 tirages, minimum 10 journées). Le script exporte également une comparaison à mois calendaires communs (moyennes des statistiques mensuelles, pas une variance poolée) et une sensibilité sur les discours postérieurs à la coupure du modèle. 2026 est incomplète.

Les graphiques communiqués montrent des fluctuations annuelles agricoles importantes et des IC souvent larges, sans rupture durable évidente de la moyenne ni diminution persistante de l'écart-type après 2022. La part agricole augmente notamment en 2025 alors que le score moyen diminue : importance thématique et tension sont deux dimensions distinctes. Ces constats visuels ne prouvent ni l'absence d'effet de l'IA ni son utilisation effective.
8. Comparaison parlement / opinion publique
political_public_analysis.py accepte un fichier de scores parlementaires, éventuellement un fichier public et un calendrier d'événements. Dans la version transmise, seuls France, UK et USA sont reconnus : l'Italie doit être ajoutée explicitement au mapping avant de l'utiliser ici.

Format public : date,country,score et éventuellement une colonne de poids positive (--public-weight). Un nombre de lignes publiques n'est pas nécessairement un nombre de répondants.

Format des événements : event,start_date,end_date,country,before_days,after_days,bin_days. Seuls event,start_date sont obligatoires. ALL désigne un événement international.

Le script calcule des moyennes mensuelles, des corrélations Pearson/Spearman des niveaux et variations mensuelles, et des décalages de −6 à +6 mois (minimum 12 paires par défaut). Un décalage positif compare le parlement au mois t à l'opinion au mois t+lag. Il permet aussi de comparer les trajectoires avant/pendant/après et les variations sur intervalles appariés, avec normalisation par la volatilité pré-événement si les échelles diffèrent. L'option --common-scale ne doit être activée que si les deux scores sont effectivement calibrés dans le même sens et la même unité. Aucune corrélation ne démontre une influence causale.
9. Guide d'exécution (PowerShell)
Depuis la racine du dépôt, en supposant les scripts placés dans scripts/ sous leurs noms d'origine sans suffixe de téléchargement (1) ou (2) :
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy pandas scipy scikit-learn matplotlib joblib statsmodels openpyxl

# Construction des modèles
python scripts/score.py --no-show
python scripts/score_aligned_pca.py --no-show
python scripts/compare.py

# Audit et interprétabilité
python scripts/score_audit.py --model results/scores_constrained/score_model.joblib
python scripts/plot_v3_pca.py --top 10

# Analyses événementielles (adapter le nom du CSV italien si nécessaire)
python scripts/event_study_v3.py --italy data/x_Italia.csv
python scripts/event_study_v3_filtered.py --italy data/x_Italia.csv
python scripts/event_study_v3_ci.py --filters min20 --italy data/x_Italia.csv

# Analyse longitudinale du Sénat
python scripts/agriculture_v3.py
Analyses optionnelles :
python scripts/faisabilité.py
python scripts/reg_temp.py --no-show
python scripts/eda_explore.py --x data/x_train_final.csv --dict data/feature_dictionary.csv
python scripts/political_public_analysis.py --public data/public_scores.csv --events data/events.csv
Les noms feature_dictionary.csv, public_scores.csv et events.csv sont des exemples à remplacer par les fichiers réels. faisabilité.py contient encore la liste d'événements de 2025–2026 et des chemins codés en dur ; ce n'est pas la liste de l'étude finale. Le script CI utilise le cache results/event_study_v3_filtered/scored_with_filters.csv s'il existe, indépendamment des paramètres de chargement : utiliser --recompute après changement de modèle, de corpus ou de dictionnaire procédural italien. Les scripts italien n'ont pas tous le même nom de fichier par défaut ; --italy évite cette ambiguïté.
10. Inventaire des treize scripts fournis
Script	Rôle	Sortie principale
eda_explore.py	Couverture, longueur, qualité des features, effets institutionnels, ACP par famille et tendances sous filtres	eda/figures/
faisabilité.py	Vérification des effectifs et journées avant/après les événements récents (60 jours, 100 discours et 5 journées de chaque côté)	event_feasibility.csv, data_coverage.csv, matrice
reg_temp.py	Exploration des six features séparées, trimestres relatifs sur ±12 mois, courbes brutes/recentrées et ajustement pour événements nationaux	results/event_study_train/
score.py	Composite, ACP classique, ACP contrainte V1, diagnostics et sauvegarde	results/scores_constrained/
score_aligned_pca.py	ACP élargie, seuils et modes d'alignement, modèles V2/V3	results/aligned_pca/
score_audit.py	Robustesse de V1 : écrêtage avec réajustement, ablation anglaise, standardisation institutionnelle	results/score_audit/
compare.py	Comparaison V1/V2/V3, huit variantes, validation temporelle et transfert FR/EN	results/three_scores/
plot_v3_pca.py	Cercle classique et cercle adapté à V3	results/pca_visualization/
event_study_v3.py	Comparaisons internationales et institutionnelles, France à composition fixe	results/event_study_v3/
event_study_v3_filtered.py	Effet de quatre filtres et comparaison à intervalles communs	results/event_study_v3_filtered/
event_study_v3_ci.py	Intervalles de confiance bootstrap des variations	results/event_study_v3_ci/
agriculture_v3.py	Analyse longitudinale agricole au Sénat et IC annuels	results/agriculture_longitudinal_v3/
political_public_analysis.py	Synchronisation descriptive parlement / opinion et événements à durée configurable	results/political_public/


11. Limites et message scientifique
- Validité de construit : la cohérence valence–activation est attendue mais le score n'est pas validé par des annotations humaines indépendantes.
- Comparabilité : les poids sont fixes entre pays, mais les lexiques, langues, traductions et pratiques parlementaires peuvent modifier les distributions. L'Italie est hors corpus d'apprentissage.
- Composition : la France agrégée peut masquer des tendances opposées entre chambres ; la dissolution est particulièrement problématique si l'Assemblée n'est plus couverte après juin 2024.
- Temporalité : les événements antérieurs à la coupure ont participé à l'apprentissage du score ; ils ne sont pas une validation externe. Les vacances parlementaires et les dates manquantes réduisent la comparabilité.
- Statistique : choisir le filtre principal et les contrastes avant l'analyse, contrôler la multiplicité, vérifier les effectifs et compléter si possible par des dates placebo et un bootstrap en blocs de journées.
- Causalité : les chocs simultanés, l'évolution des thèmes et des parlementaires empêchent d'attribuer les changements observés au seul événement ou à l'IA générative.