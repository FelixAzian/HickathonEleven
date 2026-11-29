# Valence signal study (v8 candidate)

## Decision

`submission_valence_signal_v8.csv` is a **candidate**, not a verified
competition improvement. Only UK Commons and US Congress valence predictions
change. French valence and every Arousal value are byte-for-byte equal after
CSV serialization to v7. No public leaderboard score was used to train or tune
this candidate. Keep v7, whose observed public Valence CCC is **0.51**, as the
reference until a new score is available.

## Validation design

- Independent labels: 1,020 human-rated Canadian parliamentary video clips,
  707 English and 313 French. Valence is the mean of three human sentiment
  ratings divided by 10. The contest labels are unavailable.
- Five outer folds grouped by sitting date, evaluated out of fold. Text
  vectorizers and standardizers are fitted only on each fold's training data.
- The text baseline is the existing scratch TF-IDF/Ridge parliamentary model.
  Numeric feature families are added with a fixed scale and fixed Ridge
  regularization. No pretrained model weights are loaded.
- The v7 proxy is NRC lexical valence blended with the domain text model using
  the v3 shares, then set to independent EmoBank mean and standard deviation.
  It is **not** the exact v7 pipeline: v7's full weak model cannot be recreated
  on these clips because the organizer's full feature extraction is unavailable.
- A positive affine calibration can at most reach Pearson correlation as CCC
  (before clipping). Spearman measures ordering only. Thus a pure affine
  transform changes CCC but not Pearson or Spearman.

## Understanding v7

On the saved held-out Canadian clips, the v3-like proxy and a v7-style
calibration give the following. The numbers are **external**, not challenge
scores.

| Language | Method | Pearson | Spearman | CCC | Ideal affine CCC |
| --- | --- | ---: | ---: | ---: | ---: |
| English | v3 proxy | 0.693 | 0.699 | 0.226 | 0.693 |
| English | v7-style proxy | 0.693 | 0.699 | 0.463 | 0.693 |
| French | v3 proxy | 0.468 | 0.433 | 0.173 | 0.468 |
| French | v7-style proxy | 0.468 | 0.433 | 0.321 | 0.468 |

This is consistent with the observed challenge gain from 0.32 to 0.51:
calibration fixed an important location/scale mismatch without changing the
rank signal. It does not identify the hidden target moments.

## Ablations

Grouped out-of-fold CCC on Canadian human ratings (uncalibrated candidate
models). The source text model uses English words/characters for English clips
and French words for French clips. NRC and contextual statistics are computed
from English clip text or English translations. These extractions are
approximations of the challenge's supplied feature definitions.

| Signal added to text model | English CCC | French CCC |
| --- | ---: | ---: |
| None (text baseline) | 0.636 | 0.543 |
| NRC moments | 0.691 | 0.573 |
| Context / negation / transitions | 0.689 | 0.607 |
| Sentence chunks, uniform weights | 0.685 | 0.586 |
| Sentence chunks, token-count weights | 0.688 | 0.594 |
| Sentence chunks, emotion-strength weights | 0.687 | 0.595 |
| Political/rhetorical cue counts | 0.641 | 0.568 |
| NRC + context + token chunks + political + length | **0.709** | **0.652** |
| Cross-fitted residual correction | 0.663 | 0.572 |
| Short/long residual specialists | 0.661 | 0.564 |

The three chunk-weighting variants are close. The results do **not** establish
how organizers chunk or weight speeches. The short/long specialists do not
beat the simpler global residual correction, so we do not use them. Political
cues alone add little to English, and the joint gain cannot be attributed to
one family without stronger cross-corpus evidence.

The supplied 50 GloVe coordinates were audited on 22,000 unlabeled challenge
training rows. A model using 14 NRC statistics predicts them with mean
held-out R-squared 0.179 (all 50 coordinates below 0.5). This shows that GloVe
contains variation not explained by those NRC statistics, **not** that this
variation predicts human valence. The exact embedding checkpoint is unavailable
and pretrained model weights are prohibited, so we did not claim a supervised
GloVe gain or train a transfer model on mismatched vectors.

## Candidate construction

The fixed 25% rank blend of the all-signal text model with the v7 proxy
improves grouped out-of-fold English Pearson from **0.644 to 0.687** and
Spearman from **0.653 to 0.696**. Group-bootstrap 95% interval for Pearson
gain: **[0.034, 0.051]**. At the same EmoBank scale, CCC goes from **0.453 to
0.483**. French also improves externally, but the challenge's French texts
are not the English translations required for the same NRC/chunk features.
Therefore the CSV deliberately leaves French at v7.

The candidate uses 707 English external clips to fit a scratch word+character
TF-IDF/Ridge model with NRC, negation/intensifier, emotional sequence,
sentence-chunk, political cue and length features. It predicts UK/US speeches
from their provided English `clean_text`, then blends each source with v7 at
25% while preserving v7's source-wise mean and standard deviation. No
challenge labels, leaderboard tuning, or pretrained model weights are used.

CSV audit: 372,812 rows and the official IDs/order; all values finite and in
[0,1]; all Arousal values and French Valence values equal v7. Source-wise
correlation with v7 is 0.986 (UK) and 0.988 (US). Mean absolute Valence
change is about 0.0074 in each English source, so a large public-score jump is
**not** predicted. Domain shift from Canadian to UK/US debate remains the main
uncertainty. The leaderboard score, not this external study, will decide whether
v8 beats v7 on the contest subset.

## Reproduce

Download NRC VAD v2.1 from its [official non-commercial research/education
page](https://saifmohammad.com/WebPages/nrc-vad.html); do not redistribute it.
Then run:

```sh
.venv/bin/python -m felix_work.scripts.valence_signal_study --lexicon-zip /path/to/NRC-VAD-Lexicon-v2.1.zip
.venv/bin/python -m felix_work.scripts.make_valence_signal_submission --lexicon-zip /path/to/NRC-VAD-Lexicon-v2.1.zip
.venv/bin/python -m unittest discover -s felix_work/tests -q
```
