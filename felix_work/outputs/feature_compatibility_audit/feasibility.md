# Valence: feature compatibility and information recovery

## Decision

The next useful advance is **feature provenance or genuine labels**, not another
architecture. The 214 numerical competition columns include only 22 that our
external extractor can *approximately* reproduce. No exact external match has
been established, and the public Valence score (v7: CCC 0.51) is not a valid
selection set. No new model or submission was made. v7, v8, and all Arousal
predictions remain unchanged.

This audit reads only the unlabeled competition **training** table, the supplied
feature dictionary and the locally available NRC VAD v2.1 lexicon. It does not
read competition test data, match outside records to competition rows, or infer
hidden targets. It follows [the local contest rules](../../references/Reglement_Hickathon2026.pdf),
Articles 7, 7 bis and 7 ter: no pretrained model, no reconstruction of withheld
data/labels, no unauthorized personal-data enrichment, and no scraping. External
datasets and local execution were separately confirmed by the user as allowed;
each dataset's licence and use still need checking.

## Exhaustive inventory

The companion [`excluded_features.csv`](excluded_features.csv) records the
**exact name of each of the 192 excluded columns**, dictionary family and
formula, category, Valence priority, reason and unlock condition. The source is
the English sheet of `data/Features_dictionary_EN_FR.xlsx`, restricted to the
columns actually present in `data/x_train_final.csv`. The dictionary also
describes 128 TF-IDF/SVD columns absent from this 214-column table; they are
**not** among the 192.

| Minimal route to compatibility | Count | Families and what is missing |
| --- | ---: | --- |
| Additional implementation | 15 | 14 character-level/native structural formulas plus one verified duplicate; clean-text equality must still be checked for the 14 |
| Original preprocessing required | 109 | 27 structural/token features, 24 native cue features, 38 English cue features, 20 contextual NRC features; exact tokenizer, translation, cue sets or scope rules missing |
| Exact embedding resource **and permission** required | 50 | `glove_mean_00` through `glove_mean_49`; original basis and legal permission missing |
| Scientifically justified approximation possible | 18 | Extra NRC V/A/D word statistics using the available lexicon, but exact English token stream unavailable |
| Impossible even conditionally with current evidence | 0 | No feature was proved impossible in principle; this does **not** mean it is currently reproducible |

The 22 shared names are in the [previous multi-view report](../valence_multiview_study/analysis.md#feature-compatibility).
The five categories describe the *smallest plausible prerequisite*, not a
completed reconstruction. Consequently 15 + 18 is **not** 33 newly usable
features. All 192 remain excluded from a compatible external feature matrix
today. Even the 22 shared features remain approximate. The CSV assigns each
column once, with 71 high, 92 medium and 29 low Valence-priority flags; these
flags are hypotheses, not measured importance.

If the organizers supply the exact non-embedding pipeline, its English
translation and NRC resource, then **up to 164/214 columns** (the current 22
plus 142 non-GloVe exclusions) have a plausible exact-reproduction route.
The remaining 50 GloVe columns require the exact resource **and explicit
permission** under the pretrained-model rule. These are conditional ceilings,
not features recovered by this audit. The itemized questions are in the
[organizer request](organizer_request.md); the future numerical acceptance
criteria are in the [verification protocol](verification_protocol.md).

### Empirical compatibility checks

Using an ASCII word tokenizer and NRC VAD v2.1 rescaled to [0,1], we recomputed
the NRC statistics for the first 60 English UK and 60 English US training
speeches. For `nrc_V_mean`, the mean absolute difference from the supplied
column was **0.01107** (UK) and **0.00522** (US); the fractions matching within
1e-6 were **18.3%** and **23.3%**. `nrc_word_coverage` differed by **0.02072**
and **0.00924** MAE. The discrepancy is consistent with a different token
stream or cleaning, but this test does not identify the exact cause. It rules
out claiming that our current 22-column extractor exactly reproduces the
organizers' features. French `clean_text` is in French, while these NRC/GloVe
features use English text, and the organizer's English translation is absent.

Across **all 869,896** competition training rows,
`ctx_high_arousal_fraction == nrc_A_fraction_above_060` exactly. This is the
only audit-verified exact relationship and **adds no predictive information**.
Full probe measurements are in [`metrics.json`](metrics.json).

## Where the upside is

1. **GloVe 50D: potentially high, currently blocked.** The dictionary says
   each coordinate is an average of known, nonzero English word vectors, with
   unknown words skipped and an all-zero fallback. The exact checkpoint,
   vocabulary/order, tokenization, casing, normalization of vectors (if any),
   English translation and pooling implementation are absent. Stanford lists
   several incompatible 50D releases, including 2014 Wikipedia/Gigaword 6B,
   Twitter 27B and 2024 Wikipedia/Gigaword. Matching only the dimension or a
   marginal distribution cannot align coordinates. We analyzed the **provided
   numerical values** previously, but have **not loaded or downloaded** a
   pretrained checkpoint. The contest bans pretrained models. Ask organizers
   for the exact feature generator/checkpoint hash and a written ruling before
   applying that checkpoint to external annotated texts. An organizer-provided
   legal extractor would unlock the largest currently inaccessible semantic
   family. [Official GloVe releases](https://nlp.stanford.edu/projects/glove/).
2. **Native and English discourse cues: high if exact pipeline is supplied.**
   `en_positive_frame_density`, `en_negative_frame_density`,
   `en_confrontation_density`, `en_cooperation_density`,
   `native_contrast_density` and related features could contain parliamentary
   tone beyond NRC. Their hand-curated cue lists and the English translation
   are missing. A newly invented list can be an experiment, but it is a new
   feature, **not** the same competition coordinate. On French speeches, native
   text helps with native cues, not with the missing English cues.
3. **Contextual NRC and additional word statistics: medium, with careful
   matching.** Negation, mixed valence, extreme words and first/last emotional
   gap plausibly matter for the chunk-level target. Yet the organizer's scope
   rules and English word sequence are unverified. Additional NRC quantiles
   and moments are readily approximated, but the mismatch above and their
   overlap with current NRC columns limit the chance of *independent* signal.
4. **Character/structural measures: easiest, lower expected upside.** Their
   formulas can mostly be implemented from `clean_text`; exact row matching
   against the organizer's cleaned text and regex conventions is required
   before external transfer. Mere feature count is not a priority metric.

In the earlier unlabeled multi-view study, reconstructing supplied GloVe
coordinates from the 22 shared columns achieved mean per-coordinate held-out
R2 **0.186**; cross-source performance was weaker. This shows a distinct
feature view, **not** that GloVe predicts the unknown Valence target. Private
features imputed from shared features cannot recreate lost information. See
[the prior analysis](../valence_multiview_study/analysis.md#unlabeled-multi-view-results).

## Independent supervision shortlist

| Source | Genuine label | Fit to our problem | Restriction / verdict |
| --- | --- | --- | --- |
| [Canadian emotion transcripts](https://github.com/ccochrane/emotionTranscripts) | Human-coded text sentiment and activation, separate from video ratings | Closest *continuous emotion* precedent; already used for independent evaluation | Not new supervision; target scale and country differ, no competition-row matching |
| [HanDeSeT](https://data.mendeley.com/datasets/xsvp45cbt4/2) | **Manual speech polarity toward the debate motion** (also has vote-derived label; do not confuse them) | 1,251 UK motion-speech units across 129 debates; auxiliary stance supervision only | CC BY 4.0; binary motion stance is not continuous emotional Valence. Group by debate; check corpus overlap policy before use |
| [ParlaSent, original CLARIN release](https://www.clarin.si/repository/xmlui/handle/11356/1868) | Two annotators plus reconciled six-level sentiment on parliamentary **sentences**; independent English test annotations by one annotator | UK English subset; tests contextual sentiment and discourse | CC BY-SA 4.0; 18,200 examples overall, sentence-to-speech aggregation and exact feature compatibility unresolved. Use human data only, no pretrained classifier or Hugging Face |
| [AUSSDA Austrian political sentiment](https://data.aussda.at/dataset.xhtml?persistentId=doi:10.11587/EOPCOB) | Crowd-coded negativity on 125,871 German political sentences | Independent political affect, but German and only negativity | Core files restricted/request access, custom terms; not ready for use or direct target transfer |
| [ConVote](https://www.cs.cornell.edu/home/llee/data/convote.html) | Support/oppose derived from votes, **not human emotion** | Auxiliary parliamentary stance at most | Low priority; cannot serve as genuine Valence labels |

The [ParisParl French corpus](https://zenodo.org/records/3819374) supplies
French parliamentary text and metadata, but the source does not describe
independent human sentiment/VAD labels. It is **not** a solution to the French
supervision gap. No verified French parliamentary corpus with compatible
human continuous Valence labels was found in this audit; this is a search
result, not a claim that none exists. Do not import challenge-matching
public parliamentary records to recover withheld data or labels.
The task-specific use and evaluation gates for the four human-annotated
corpora are in the [independent-supervision plan](independent_supervision.md).

## What would unlock a real next step

Ask the organizers, in this order:

1. Is `valence_chunks_weighted_mean` an aggregate of human ratings or of an
   automated chunk scorer? What are the chunk boundaries, weights, scale,
   missing-value policy and source modality? The column name alone does not
   establish any of these.
2. Can they supply the **original feature-extraction code** or exact
   tokenizer, cleaner, translation pipeline, NRC matching rules and cue sets?
   A small organizer-approved paired raw/feature sample would allow exact
   numerical checks without reconstructing hidden test rows.
3. Which GloVe checkpoint/hash, vocabulary, token treatment and normalization
   produced `glove_mean_*`? Does the pretrained-model ban permit use of that
   organizer-supplied resource **solely to reproduce supplied features on
   independent external labelled corpora**? Until explicit permission: no.
4. Is there an organizer-approved labeled development set or additional
   parliamentary affect annotations? A validation set with the *same target
   definition* is more valuable than a larger surrogate corpus.

After those answers, the first controlled test should be exact row matching
of feature extraction, then a source/debate-grouped comparison of NRC-only,
compatible GloVe, discourse and combined models on genuinely independent
annotations. HanDeSeT's manual label could test whether the newly compatible
features predict motion-directed speech polarity; it would **not** by itself validate
competition CCC. Keep a fresh held-out group and do not select repeatedly on
the Canadian dates or the public leaderboard. No further domain adaptation,
distillation, autoencoding or imputation is justified without a new source of
information.

## Reproduction

```sh
.venv/bin/python -m felix_work.scripts.feature_compatibility_audit \
  --lexicon-zip /tmp/NRC-VAD-Lexicon-v2.1.zip
.venv/bin/python -m unittest discover -s felix_work/tests -q
```

The lexicon archive is a local prerequisite, not redistributed. The inventory
and test are in `scripts/feature_compatibility_audit.py` and
`tests/test_feature_compatibility_audit.py`. This report is a feasibility
assessment, not evidence of a higher competition score.
