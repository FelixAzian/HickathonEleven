# Valence mechanism study

## Decision

No new submission. The experiments find a reproducible **small additional
signal** from French/English text plus portable NRC/context features, but not
the requested breakthrough beyond the observed v7 public Valence CCC of 0.51.
v7 and v8 files remain unchanged, and no Arousal prediction was edited. v8 has
not been verified against public contest labels here.

## Rules and target uncertainty

The local `felix_work/references/Reglement_Hickathon2026.pdf` (Articles 7, 7 bis, 7 ter) prohibits
pretrained models, scraping and reconstruction of hidden test data or labels.
The user confirmed that external datasets and local execution are permitted.
The rules inspected do **not explicitly permit transductive adaptation on the
unlabeled test set**. This experiment reads the competition's unlabeled
`x_train_final.csv` only for a distribution audit, never `x_test_final.csv`.
No external text is joined to competition rows, and no leaderboard score is
used to select methods.

The name `valence_chunks_weighted_mean` is compatible with an automated
chunk-level scorer and weighting, but does not establish it. We found no
official code or target annotation specification distinguishing this from
human ratings. The independent labels used below are **human** valence
ratings; neither is a challenge label. Therefore any source-domain CCC is not
a forecast of contest CCC.

## Experiment design

- EmoBank sentences are grouped by their original document **before**
  generating synthetic documents. There are 1,421 training examples, including
  mixed positive/negative sequences, and 214 held-out examples from 34 untouched
  source documents. Contiguous document sizes cycle through 3, 6, 12 and 24
  sentences. Synthetic targets use human sentence ratings with uniform,
  word-count, or emotion-strength-weighted averages. The last weighting is an
  ablation, **not** a claim about organizer weights.
- Features include NRC moments, negation/contrast and emotional-sequence
  statistics, sentence-chunk summary statistics, political cues and length.
  A Ridge and small gradient-boosted surrogate are fitted from scratch.
- Independent transfer test: 1,020 human-rated Canadian parliamentary clips,
  split into five folds grouped by sitting date, separately for 707 English
  and 313 French clips. The v7/v8 references are **proxies**, because the exact
  organizer feature generator and labels are unavailable. All text
  vectorizers, scalers, and proxy normalization statistics use training folds
  only. The v8 proxy changes English only, like the saved v8 submission.
- Domain adaptation uses unlabeled *training-fold Canadian* features to allow
  genuine held-out evaluation. CORAL, density-ratio weighting, a scratch
  gradient-reversal model, denoising and masked-feature autoencoders, and a
  naive self-training control are compared with source-only transfer. This is
  a **simulation** of adaptation, not a claim that an adaptation to the
  challenge training distribution has been validated. The self-training
  control has no independently validated challenge teacher and must not be
  interpreted as the requested teacher-based semi-supervised method.

## Results

On held-out synthetic documents, Pearson for the token-weighted target rises
from **0.667** using NRC mean alone to **0.699** with Ridge and **0.709**
with the nonlinear surrogate. For uniform weighting, nonlinear Pearson is
0.712; for emotion-strength weighting it is 0.728. This demonstrates that
document moments can predict *constructed* chunk aggregates. It does not
identify the organizer's weighting. A separate existing chunk search found
that the dev-selected semantic/pooling method had held-out token-target CCC
**0.391**, versus **0.426** for a whole-document scorer (cluster interval
for the difference: [-0.074, 0.008]). Thus semantic chunking itself did not
survive that independent test. The gap between whole-document and token-pooled
predictions increased modestly with log length (Pearson **0.277**) in that
simulation, but no corresponding challenge-label evidence exists.

Five-fold Canadian grouped results below. `CCC*` is the largest CCC attainable
by a positive affine recalibration on the **same validation labels**; it equals
Pearson here and is only a diagnostic upper bound, not a deployable estimate.

| Language | Model | Pearson / CCC* | Spearman | CCC | Pearson gain vs v8 proxy, 95% date bootstrap |
| --- | --- | ---: | ---: | ---: | ---: |
| English | v7 proxy | 0.643 | 0.651 | 0.453 | -0.042 |
| English | v8 proxy | 0.685 | 0.694 | 0.483 | reference |
| English | v8 + synthetic surrogate | 0.676 | 0.679 | 0.477 | -0.009 [-0.018, -0.000] |
| English | v8 + portable text/feature model | **0.708** | **0.717** | **0.499** | **+0.023 [0.017, 0.028]** |
| French | v7 = v8 proxy | 0.533 | 0.542 | 0.373 | reference |
| French | v8 + synthetic surrogate | 0.548 | 0.547 | 0.383 | +0.015 [0.001, 0.029] |
| French | v8 + portable text/feature model | **0.590** | **0.592** | **0.413** | **+0.057 [0.038, 0.077]** |

The portable model uses the original French clip text plus NRC/context
statistics computed on English clip translations. The corresponding challenge
columns exist, but the organizer's exact translation and extraction pipeline
are not available. Thus this is a promising **French strategy**, not a
reproducible guarantee for French challenge rows. It helps short and long
clips: French Pearson 0.507 to 0.566 for shorter clips, 0.578 to 0.628 for
longer clips. English gains are 0.655 to 0.683 and 0.718 to 0.733. Residual
correlation with the v8 proxy is still 0.996 (French) and 0.998 (English),
so the new predictor largely follows the same signal; it is not a major new
source of independent information.

Domain shift is strong: an independent domain classifier separates synthetic
from Canadian features with held-out AUC **0.918** in English and **0.922** in
French. Source-only synthetic transfer gives Pearson 0.451/0.450 (EN/FR).
CORAL gives 0.443/0.427, density-ratio weighting 0.414/0.419,
domain-adversarial learning 0.374/0.430, denoising autoencoder 0.453/0.444,
masked feature modelling 0.451/0.444, and naive self-training 0.451/0.450.
None supplies a robust gain over source-only, let alone v8. Several
autoencoder fits reached their iteration limit, so their negative results are
suggestive rather than definitive. More unlabeled rows cannot establish the
missing target semantics.

The Italian file is unlabeled. In a sampled audit, its mean `nrc_V_mean` is
0.570, close to UK/US (0.569/0.573) but above the French sources
(0.549/0.541). Its mean `log_n_words` is 3.17, nearer the French sources
(3.03/2.97) than UK/US (4.04/3.90). This mixed profile offers no justified
Italian-to-French label transfer. The 50 supplied GloVe coordinates are not
used as supervised transfer features because the exact compatible extractor
and permitted from-scratch basis are unavailable. Existing unlabeled audits
show independent variation, not proven valence relevance.

## Interpretation and next evidence

The sharpest observation is a target-definition gap: source-human-ratings
models and sophisticated synthetic chunk models do not reproduce the
competition's unknown target merely by matching feature distributions. The
portable text/feature model improves genuine external parliamentary labels,
especially in French, but still mostly changes the same ranking as v8. It
does not justify claiming a large jump beyond public CCC 0.51 or replacing
v7/v8 now.

The most valuable missing evidence is an organizer-approved, labeled
validation set or the documented target-generation code (including chunk
boundaries, scoring model, and weights). A compatible original feature
extractor and translation pipeline would also allow direct supervision of
the provided 214-dimensional representation. Without one of these, further
synthetic-target tuning or transductive learning is unlikely to be a robust
route to the leaderboard leader.

Reproduce the new experiment with:

```sh
.venv/bin/python -m felix_work.scripts.valence_mechanism_study --lexicon-zip /tmp/NRC-VAD-Lexicon-v2.1.zip
.venv/bin/python -m unittest discover -s felix_work/tests -q
```

The NRC VAD archive is downloaded separately from its official educational
research page and is not redistributed in this repository. Full numerical
output is in `metrics.json`.
