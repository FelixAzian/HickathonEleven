# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Shared constants for the topic x parliament x public study."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = ROOT / "data"          # contest-data derivatives (git-ignored)
EXTERNAL = ROOT / "external"  # public external data (GDELT cache, Trends exports)
FIGS = ROOT / "figures"
for d in (DATA, EXTERNAL, FIGS):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "eda"))
sys.path.insert(0, str(REPO / "opinion"))
from eda_explore import PROCEDURAL  # noqa: E402,F401

LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
COUNTRY = {"assemblee": "FR", "senat": "FR", "uk_commons": "UK", "us_congress": "US"}
EMOTION = {"intensity": "nrc_V_mean_abs_neutral", "valence": "nrc_V_mean",
           "arousal": "ctx_high_arousal_fraction"}

# Keyword dictionaries (case-insensitive; (?-i:...) = case-sensitive acronyms).
TOPICS = {
    "immigration": {
        "fr": r"\bimmigr\w*|\bmigrant\w*|\bmigratoire\w*|\bdemandeurs? d'asile|\bdroit d'asile|\basile\b|"
              r"\bréfugié\w*|\bsans[- ]papiers|\bregroupement familial|\bnaturalisation\w*|\bclandestin\w*|"
              r"\btitres? de séjour|\breconduites? à la frontière",
        "en": r"\bimmigra\w*|\bmigrants?\b|\bmigration\b|\basylum\b|\brefugees?\b|\bdeport\w*|"
              r"\bborder (?:security|wall|control\w*|patrol)|\billegal aliens?|\bundocumented|\bnaturali[sz]ation"},
    "climat": {
        "fr": r"\bclimat\w*|\bréchauffement|\bgaz à effet de serre|\bémissions? de (?:co2|carbone|gaz)|\bcarbone\b|"
              r"\btransition (?:écologique|énergétique)|\bbiodiversit\w*|\benvironnement\w*|"
              r"\bénergies? renouvelables?|\béolien\w*|\bpollution\w*|\b(?:crise|urgence) écologique",
              # audit: 'écologiste(s)' mostly = the parliamentary group, removed
        "en": r"\bclimate\b|\bglobal warming|\bgreenhouse gas\w*|\bcarbon\b|\bemissions?\b|\bnet zero|"
              r"\brenewable\w*|\bwind (?:power|farms?|energy)|\bsolar\b|\bbiodiversity|\benvironment\w*|\bpollution"},
    "europe": {
        "fr": r"\beurop\w*|\bbruxelles|\bzone euro|\bbrexit|\btraité de lisbonne|\bschengen|(?-i:\bUE\b)",
        "en": r"\beuropean union|(?-i:\bEU\b)|\bbrussels|\bbrexit|\beurozone|\bsingle market|\bcustoms union|"
              r"\barticle 50|\beuropean commission|\beurope\b|\beuropean\b"},
    "sante": {
        "fr": r"\bsanté\b|\bhôpita\w*|\bcovid|\bcoronavirus|\bépidémi\w*|\bpandémi\w*|\bvaccin\w*|\bmédecins?\b|"
              r"\bsoignants?\b|\bmaladies?\b|\bpatients?\b|\bsanitaires?\b|\bconfinement",
        "en": r"\bhealth\b|\bhospitals?\b|(?-i:\bNHS\b)|\bcovid|\bcoronavirus|\bpandemic|\bepidemic|\bvaccin\w*|"
              r"\bdoctors?\b|\bnurses?\b|\bpatients?\b|\bmedicare|\bmedicaid|\bdiseases?\b|\bhealthcare|"
              r"\bobamacare|\baffordable care act"},
    "securite": {
        # audit: bare 'police' is often 'pouvoirs de police' (administrative) -> replaced
        "fr": r"\bterroris\w*|\battentats?\b|\bdélinquan\w*|\bcriminalit\w*|\bsécurité intérieure|"
              r"\bpolice (?:nationale|municipale|judiciaire)|\bforces de l'ordre|"
              r"\bpoliciers?\b|\bgendarm\w*|\bradicalisation|\bdjihad\w*|\bjihad\w*",
        "en": r"\bterror\w*|\bpolice\b|\bpolicing|\bcrimes?\b|\bcriminals?\b|\bguns?\b|\bfirearms?|\bextremis\w*|"
              r"\bradicali[sz]\w*|\bhomeland security|\bjihad\w*|\bshootings?\b"},
    "economie": {
        "fr": r"\bchômage|\bemplois?\b|\bcroissance\b|\binflation|\bpouvoir d'achat|\bsalaires?\b|\bdéficits?\b|"
              r"\bdette publique|\bimpôts?\b|\bproductivit\w*|(?-i:\bPIB\b)|\brécession|\bcompétitivit\w*",
        "en": r"\bunemployment|\bjobs?\b|\bemployment|\beconom(?:y|ic|ies)\b|\binflation|\bwages?\b|(?-i:\bGDP\b)|"
              r"\brecession|\bdeficits?\b|\bnational debt|\btax(?:es|ation)?\b|\bcost of living|\bproductivity"},
    "ia_numerique": {
        "fr": r"intelligence artificielle|(?-i:\bIA\b)|\bchatgpt|\balgorithm\w*|\bnumérique\b|"
              r"\bdonnées personnelles|\bplateformes? (?:numériques|en ligne)|\bréseaux sociaux|\bcybers\w*|"
              r"\bdeepfakes?|\bapprentissage automatique",
        "en": r"artificial intelligence|(?-i:\bAI\b)|\bchatgpt|\balgorithm\w*|\bmachine learning|\bdigital\b|"
              r"\bsocial media|\bonline platforms?|\bcyber\w*|\bdeepfakes?|\bdata protection|\bbig tech"},
}
AI_STRICT = {
    "fr": r"intelligence artificielle|(?-i:\bIA\b)|\bchatgpt|apprentissage automatique|\bdeepfakes?|"
          r"\bmodèles? de langage",
    "en": r"artificial intelligence|(?-i:\bAI\b)|\bchatgpt|\bgenerative ai|\bmachine learning|\bdeepfakes?|"
          r"\blarge language models?",
}
# Precision gate (manual audit, 02b/02c): topic x language below 80 % -> excluded from the MAIN
# results (still reported as secondary). Audit showed only the first 800 characters, so precision
# is likely underestimated; the exclusion is the conservative choice.
PRECISION_FAIL = {("fr", "climat"), ("fr", "europe"), ("fr", "securite")}
TOPIC_RE ={t: {l: re.compile(p, re.I) for l, p in d.items()} for t, d in TOPICS.items()}
AI_RE = {l: re.compile(p, re.I) for l, p in AI_STRICT.items()}

EVENTS = {
    "2015-09-01": "Crise migratoire",
    "2016-06-23": "Référendum Brexit",
    "2020-03-15": "Covid (confinements)",
    "2022-02-24": "Invasion de l'Ukraine",
    "2022-11-30": "ChatGPT",
}
