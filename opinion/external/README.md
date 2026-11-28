# Ressources externes (publiques)

| Fichier | Source | Licence / citation |
|---|---|---|
| `nrc/` (non versionné) | NRC VAD Lexicon v1, saifmohammad.com/WebPages/nrc-vad.html | Usage recherche, non commercial. Mohammad (2018), ACL. |
| `emobank.csv`, `emobank_meta.tsv` | github.com/JULIELab/EmoBank | CC-BY-SA 4.0. Buechel & Hahn (2017), EACL. |
| `trends_*.csv` (optionnel) | Export **manuel** depuis trends.google.com (pas de pytrends : scraping interdit, art. 7 ter) | Google Trends |

## Google Trends : téléchargement manuel
1. Aller sur trends.google.com/trends/explore.
2. Choisir le pays **Royaume-Uni** et la période personnalisée **2015-06-01 → 2019-12-31** (sur moins de 5 ans, les données sont hebdomadaires).
3. Taper **un seul terme** par export (exemple : `Brexit`).
4. Cliquer sur l'icône de téléchargement du graphique « Intérêt au fil du temps ».
5. Enregistrer le fichier ici sous le nom `trends_<terme>.csv` (exemple : `trends_brexit.csv`).
6. Noter ci-dessous la date du téléchargement : Google rééchantillonne ses données, donc un export n'est pas parfaitement reproductible.

| Fichier | Terme | Date de téléchargement |
|---|---|---|
| | | |
