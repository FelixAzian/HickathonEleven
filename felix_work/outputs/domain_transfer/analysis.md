# Domain-transfer experiment (2026-11-28)

## Question

Does a model trained from scratch on human-rated parliamentary text add a
predictive signal beyond NRC VAD v2.1 lexical means? This is an offline test,
not an estimate of the hidden H!ckathon CCC.

## Data and protocol

- Canadian House of Commons clips: 707 English originals, 313 French originals.
  Targets are the mean of three human **text-coder** sentiment and activation
  ratings, divided by 10. These ratings are not the competition targets.
- Grouped train/dev/test split by debate date, independently for each language.
  Counts: English 422/143/142, French 192/62/59. Word and character TF-IDF
  vectorizers are fitted only on training text. Feature type and Ridge alpha
  are chosen on dev; test is used once for evaluation.
- The English general-domain reference is a from-scratch Ridge model trained
  on 10,061 human-rated EmoBank sentences. Its hyperparameters are selected
  on the Canadian dev split, never on the test split.
- The NRC reference uses the official v2.1 **unigram** lexicon, with each score
  transformed by `(score + 1) / 2`. It is averaged over matched words in the
  English transcripts; French clips use their provided English translations.
  The regex tokenizer is approximate, so this is not an exact reproduction of
  the organizer's `nrc_*` features. The downloaded lexicon remains outside the
  repository because NRC disallows redistribution.
- No pretrained model weights, hidden labels or leaderboard tuning are used.

## Held-out results

CCC on Canadian clips:

| Language | Target | NRC mean | EmoBank model | Parliamentary model | 40%/35%/25%/10% NRC blend |
|---|---|---:|---:|---:|---:|
| English | Valence | 0.169 | 0.198 | 0.554 | 0.226 |
| English | Arousal | -0.011 | 0.120 | 0.371 | 0.050 |
| French | Valence | 0.126 | n/a | 0.425 | 0.173 |
| French | Arousal | 0.021 | n/a | 0.153 | 0.032 |

The last column mixes each NRC reference with the parliamentary model after
standardizing and then restoring the NRC mean and standard deviation. Shares
are 0.40/0.35 for English valence/arousal and 0.25/0.10 for French. With 2,000
ordinary test-row bootstrap resamples, the blend-minus-NRC CCC intervals are:
English valence [0.038, 0.076], English arousal [0.039, 0.084], French valence
[0.019, 0.075], French arousal [0.004, 0.017]. These are conditional on this
small external corpus and do not account for domain shift.

The same blend against the *EmoBank* reference on English clips raises CCC
from 0.198 to 0.298 for valence and from 0.120 to 0.190 for arousal. Its
bootstrap gain intervals are [0.066, 0.134] and [0.037, 0.105]. This general
model is **not** the actual challenge baseline.

## Pooling decision

The direct parliamentary model beat a 40-word, token-weighted chunk variant
on the same held-out Canadian clips: English valence 0.554 versus 0.544,
English arousal 0.371 versus 0.354, French valence 0.425 versus 0.419,
French arousal 0.153 versus 0.144. A separate pseudo-document experiment did
not show a robust semantic-chunking gain. The main submissions therefore use
whole-document inference. `submission_chunk40_*` are archived experimental
variants, **not** recommended first submissions.

## Submission files

- `submission_domain_valence.csv`: only valence differs from the existing weak
  supervision submission; use for the **Valence** task.
- `submission_domain_arousal.csv`: only arousal differs; use for **Arousal**.
- `submission_domain_combined.csv`: both new predictions in one file; it can
  be submitted to either task, although the isolated files make it easier to
  attribute any score change to one target.

Both have 372,812 rows and the template's three columns and ID order. Within
each source, a conservative rank blend with the old predictions preserves
their mean and standard deviation before clipping. This protects against an
arbitrary target-scale shift, but it cannot correct a pre-existing scale error.
The exact hidden target-generation mechanism, chunk sizes, weights and
calibration remain unknown. NRC v2.1 being the source of `nrc_*` features does
**not** establish that the hidden targets are lexical averages.

## Reproduction

```sh
.venv/bin/python -m felix_work.scripts.domain_transfer
.venv/bin/python -m felix_work.scripts.evaluate_nrc_reference --lexicon-zip /path/to/NRC-VAD-Lexicon-v2.1.zip
.venv/bin/python -m felix_work.scripts.make_domain_submission
.venv/bin/python -m unittest discover -s felix_work/tests -v
```

Official lexicon: https://saifmohammad.com/WebPages/nrc-vad.html

Canadian replication corpus: https://github.com/ccochrane/emotionTranscripts

EmoBank: https://github.com/JULIELab/EmoBank
