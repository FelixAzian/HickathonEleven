# Données externes publiques

## Google Trends : export manuel (pas de scraping, art. 7 ter)
**6 fichiers à produire**, 2 par pays.

1. Aller sur trends.google.com/trends/explore.
2. Pays : **France**, puis **Royaume-Uni**, puis **États-Unis**.
3. Période : **personnalisée, 01/01/2004 → 31/12/2025**. Sur une si longue période, les données sont mensuelles.
4. Taper chaque terme, puis choisir dans la liste déroulante l'entrée marquée **« Sujet »** (et non « Terme de recherche »). Les sujets sont indépendants de la langue.
   - **Export 1 (Sujets) :** Immigration · Changement climatique · Union européenne · Santé · Terrorisme
   - **Export 2 :**
     - Sujets : Chômage · Inflation · Criminalité ;
     - **terme de recherche** dans la langue du pays : `intelligence artificielle` (FR) ou `artificial intelligence` (UK/US) ;
     - si possible, « IA générative ».

     « Économie » et « Intelligence artificielle » n'existent pas comme Sujets. Le script reconnaît Chômage, Inflation, Salaire minimum, IA générative et le terme de recherche.
5. Cliquer sur l'icône de téléchargement du graphique « Intérêt au fil du temps ».
6. Enregistrer ici sous les noms `trends_FR_1.csv`, `trends_FR_2.csv`, `trends_UK_1.csv`, `trends_UK_2.csv`, `trends_US_1.csv` et `trends_US_2.csv`.
7. Noter ci-dessous la date du téléchargement : Google rééchantillonne ses données, donc un export n'est pas parfaitement reproductible.

Le script `05_load_trends.py` reconnaît les sujets d'après l'en-tête des colonnes, en français ou en anglais. La normalisation commune à un export (0–100) n'a pas d'importance : l'analyse n'utilise que les variations à l'intérieur de chaque série.

| Fichier | Date de téléchargement | Par |
|---|---|---|
| | | |

## GDELT
L'API DOC 2.0 est gratuite et officielle (`05_fetch_gdelt.py`). Le cache brut (`gdelt/`) n'est pas versionné. Le fichier agrégé `gdelt_monthly.csv` l'est.
