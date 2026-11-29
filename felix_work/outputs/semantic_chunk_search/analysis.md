# Semantic chunking and chunk weights

This is an offline **hypothesis test**, not a reconstruction of the hidden
competition targets. It does not identify how the organizers define chunks or
their weights. The current best submitted `v3` scores visible in the user's
screenshots are 0.32 (valence) and 0.14 (arousal); the leaderboard leader's
valence score is 0.83. These numbers cannot be compared directly with the
offline CCCs below because the datasets and targets differ.

## Design

- Assemble 939 non-overlapping pseudo-documents from EmoBank sentences, with
  human V/A ratings. The constructed document target is separately the
  token-weighted or uniform average of the sentence ratings. These two target
  definitions are assumptions, not organizer labels.
- Split by original source document: 457 train, 251 development, 231 test
  pseudo-documents, with 27 independent source documents in the test split.
- Train the same TF-IDF + Ridge sentence predictor for every chunking method.
  Fit the lexical SVD semantic representation and transition thresholds on
  training data only. Select Ridge regularization and each target's chunking
  and weighting variant on development data only.
- Compare whole text, fixed 60/100-token windows, sentence boundaries, and
  nine semantic configurations with adjacent-sentence cosine transitions.
  The semantic thresholds are training-similarity quantiles 0.2, 0.35, 0.5;
  minimum/maximum chunk sizes are 20/80, 40/100, or 40/160 tokens. Pool with
  token, word, character, uniform, or predicted-intensity weights.
- Evaluate only the development-selected method on the untouched test split.
  Confidence intervals use a paired bootstrap by original source document.

## Results

| Constructed target | Prediction | Development CCC | Test CCC | Whole-text test CCC | Test difference vs whole (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: |
| Token-weighted valence | Semantic q=.5, 20/80, character weights | 0.555 | 0.391 | 0.426 | -0.034 [-0.074, 0.008] |
| Token-weighted arousal | Semantic q=.5, 40/100, token weights | 0.421 | 0.338 | 0.357 | -0.019 [-0.073, 0.030] |
| Uniform valence | Fixed 60, uniform weights | 0.543 | 0.405 | 0.421 | -0.016 [-0.060, 0.021] |
| Uniform arousal | Fixed 60, token weights | 0.425 | 0.352 | 0.359 | -0.007 [-0.056, 0.037] |

The semantic variants really split the long texts: depending on parameters,
59%-84% of held-out pseudo-documents have multiple chunks. They nevertheless
do not beat the same predictor on whole text after development selection.
The confidence intervals are broad, so this is evidence against claiming a
*demonstrated* gain, not proof that semantic chunking never helps.

The Canadian parliamentary corpus has a median of 22 words per annotated
clip, whereas the competition speeches are often much longer. It is too short
to establish a reliable contest-specific weighting rule. The pseudo-document
target also partly favors its own chosen averaging rule; this experiment
cannot establish the actual organizer weighting, or infer the target model.

## Decision

Keep the existing `submission_domain_combined.csv` as the current candidate.
Do not generate a new submission from this search: the selected methods lose
on independent data for both targets. Further chunking work needs either
organizer documentation of the target pipeline or a genuinely labeled,
long-form external corpus closer to the competition speeches. A high-scoring
leaderboard entry alone does not imply that chunking is the missing factor.

Reproduce with `.venv/bin/python scripts/semantic_chunk_search.py`. All
configuration statistics and exact scores are in `metrics.json`.
