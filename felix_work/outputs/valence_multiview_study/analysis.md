# Valence: distillation and multi-view audit

## Decision

No new submission. Preserve v7 (public Valence CCC 0.51), v8 and every Arousal
prediction. On independent Canadian human ratings, a text-plus-numeric Teacher
outperforms the 22-feature numerical Student, but the Student does not inherit
enough of that improvement. Extra features **when observed** help in English;
reconstructing them from the shared view does not. This is not evidence that
any of these external-label models would improve the unknown contest target.

## Scope and rules

The local competition rules (`felix_work/references/Reglement_Hickathon2026.pdf`, Articles 7, 7 bis,
7 ter) ban pretrained models and reconstruction of hidden test data/labels.
The user confirmed that external datasets and local execution are allowed.
Only **unlabeled competition training rows** (`data/x_train_final.csv`) were
read for multi-view training. No `x_test_final.csv`, hidden labels, external
pretrained checkpoint or leaderboard feedback enters these fits. The supplied
50-dimensional GloVe *feature values* were analyzed as already provided; no
GloVe model was loaded. The Canadian corpus is independently human-rated.

The target name `valence_chunks_weighted_mean` is still insufficient to
identify whether the organizers used human ratings, an automated chunk scorer,
or which chunk weights they used. Nothing here resolves that uncertainty.

## Feature compatibility

The actual training table has **214 numerical columns** (not the dictionary's
342), plus `id`, `clean_text`, `date`, `source`. The current external extractor
approximately reproduces **22 candidate shared columns**, listed exactly:

`nrc_word_coverage`, `nrc_V_mean`, `nrc_V_std`, `nrc_V_q10`, `nrc_V_q90`,
`nrc_V_fraction_below_040`, `nrc_V_fraction_above_060`, `nrc_A_mean`,
`nrc_A_std`, `nrc_A_q10`, `nrc_A_q90`, `nrc_A_fraction_above_060`,
`nrc_D_mean`, `nrc_D_std`, `ctx_negation_scope_hit_fraction`,
`ctx_negation_scope_valence_mean`, `ctx_intensifier_scope_hit_fraction`,
`ctx_intensifier_scope_magnitude_mean`, `ctx_valence_abs_adjacent_change`,
`ctx_emotional_run_max`, `ctx_emotional_run_mean`, `log_n_words`.

The Student also uses six deterministic interactions of these columns, making
28 input coordinates, **not** 28 independently reproducible source columns.
Even the 22 are not proven exact matches: tokenizer, translation, cue lists
and missing-token behavior may differ. Consequently the number of *verified
exactly identical* externally reproduced columns is **zero**; 22 is the
working approximate shared set. The NRC VAD lexicon scaling is compatible
with the supplied mean/statistics, but extractor equality has not been
audited row by row.

| Excluded family | Columns | Why compatibility is not established | Permitted route to compatibility |
| --- | ---: | --- | --- |
| Structural/length/punctuation | 28 | Exact cleaning, tokenizer and sentence splitting unknown | Organizer extractor or row-matched audit against permitted training text |
| Additional NRC statistics | 18 | Same lexicon, but exact tokenization, translation and no-hit rules unverified | Exact tokenizer/translation pipeline and row-level comparison |
| Supplied GloVe coordinates | 50 | Exact pretrained basis/checkpoint and tokenizer unavailable; loading a pretrained model is prohibited | Organizer-provided legal extractor or compatible derived features; do not assume another 50D basis aligns |
| Native-language cues | 37 | Original-language cue dictionaries and preprocessing unavailable | Organizer cue lists/extractor and language-specific row audit |
| English discourse cues | 38 | English translation and cue dictionaries unavailable | Organizer translation/cue pipeline and row audit |
| Additional `ctx_*` features | 21 | Exact local scopes, sequence rules and punctuation handling unavailable | Organizer extraction code and row audit |

Total excluded: **192**. The exact names of every excluded column, grouped by
family, are in [`metrics.json`](metrics.json) under `inventory.private_families`.
CCA, PLS, contrastive learning and imputation cannot establish coordinate
compatibility by themselves. The dictionary also documents TF-IDF/SVD blocks
not present in this actual 214-column table; they are not counted above.

## Design

The unlabeled challenge audit sampled 8,613 rows across all four sources from
`x_train_final.csv`. A stratified 75/25 split by source was used for
reconstruction diagnostics. Shared and private scalers, Ridge reconstruction,
CCA, PLS and a linear two-view InfoNCE model were fitted on its training
portion only. GloVe and discourse-feature diagnostics use its held-out
portion. A separate leave-one-source-out check probes domain stability.

For human-label experiments, French and English Canadian clips are split by
sitting **date**, with the same frozen 25% holdout as the preceding distillation
study (French 91 clips / 25 dates; English 179 clips / 26 dates). CCA, PLS,
InfoNCE, imputers and Student fits use the outer training dates only.
Teachers are trained out of fold by date before producing Student soft labels.
French Teacher `hybrid_full` and English Teacher `hybrid_portable` were chosen
on the earlier inner development split; distillation weight 0.5 and the
multi-view variants below are fixed comparisons, not holdout-selected models.

The Canadian dataset has 68 locally extracted numeric coordinates. Its
22-coordinate shared core is analogous to the challenge shared view; its
remaining 46-dimensional private view is **not the same coordinate system** as
the challenge's 192-dimensional private view. The Canadian missing-view
experiment therefore tests the principle of conditional imputation, not exact
challenge deployment. One additional experiment applies the Ridge imputer
trained on challenge TRAIN to Canadian shared features and trains a Canadian
Student on the resulting synthetic competition-private coordinates. At
competition inference, replacing these imputed inputs with actual private
values would create an unvalidated train/inference distribution mismatch.

These date holdouts were already scored in the previous distillation turn.
They were isolated from *this* study's fitting and calibration, but cannot
honestly be called pristine or a fresh confirmatory test. The French character
text ablation was also inspected after the first holdout run and is
exploratory. Further selection on these same dates would overfit.

## Unlabeled multi-view results

On random held-out challenge TRAIN rows, linear reconstruction of all 192
private columns from 22 shared columns has mean per-coordinate R² **0.276**
(median **0.162**). For GloVe alone, mean R² is **0.186**. Thus GloVe is not
determined by the NRC/context shared view, but its residual is not proven to
predict Valence. Six held-out CCA canonical correlations range from **0.748**
to **0.990**; this mainly reflects abundant redundant derived statistics, not
new target information. Linear InfoNCE gives mean matched-view cosine **0.865**
versus **0.015** for permuted pairs, showing that it learned cross-view
structure, not that this structure predicts emotion.

Adding the actual supplied GloVe block to the shared variables improves
held-out R² for `en_cooperation_density` from **0.044** to **0.165**, for
`en_positive_frame_density` from **0.054** to **0.084**, and for
`en_negative_frame_density` from **0.042** to **0.054**. It slightly worsens
`en_confrontation_density` (**0.021** to **0.017**). These are semantic proxy
features, not Valence labels. The GloVe representation has some complementary
structure; its *emotional* predictive value remains unverified.

Cross-source reconstruction is weaker: leaving out `assemblee`, `senat`,
`uk_commons`, or `us_congress` gives pooled private R² **0.272**, **0.288**,
**0.077**, and **-0.004**, respectively; pooled GloVe R² **0.134**,
**0.144**, **0.004**, and **-0.074**. Random-row reconstruction overstates
cross-parliament portability. Nearly constant columns are handled by pooled
R² rather than averaging unstable per-column R².

## Independent Canadian date holdout

Scores below are Pearson / Spearman / CCC. The same-holdout optimal positive
affine CCC diagnostic equals Pearson; it is **not** a deployable calibration.
No model was calibrated on these holdout labels.

| Model | French | English |
| --- | ---: | ---: |
| Numerical-only Student (22 shared + 6 interactions) | .510 / .481 / .486 | .499 / .486 / .407 |
| Distilled Student, 50% strict OOF Teacher labels | .537 / .494 / .480 | .512 / .506 / .404 |
| Oracle: actual local private features also observed | .567 / .573 / .542 | .575 / .605 / .527 |
| CCA shared projection + Student | .509 / .481 / .486 | .495 / .483 / .413 |
| PLS shared projection + Student | .510 / .483 / .486 | .499 / .487 / .408 |
| Scratch contrastive shared projection + Student | .505 / .477 / .482 | .497 / .484 / .410 |
| Conditional imputation of local private view | .507 / .479 / .484 | .493 / .481 / .407 |
| Competition-TRAIN imputation on external shared view | .505 / .473 / .487 | .477 / .462 / .399 |

Date-bootstrap 95% intervals for Pearson gain over the direct Student:
distillation **[.004, .053]** French and **[.003, .022]** English; oracle
private view **[-.059, .169]** French and **[.026, .129]** English; challenge
imputation **[-.020, .010]** French and **[-.031, -.013]** English. The
corresponding distillation CCC-gain intervals cross zero in both languages
(French **[-.029, .025]**, English **[-.011, .005]**). Therefore distillation
adds a small ranking signal on these dates, but does not improve raw CCC.
All methods are strongly residual-correlated with the direct Student (for
challenge-view imputation, **0.998** in both languages).

The previously evaluated text Teacher advantage remains large: French
`hybrid_full` Pearson/CCC **.610/.580** and English `hybrid_portable`
**.747/.721**, versus the direct numerical Students above. French
`hybrid_portable_char` reaches **.636/.588** on these dates, but this
post-hoc ablation is exploratory and the character representation is not a
compatible numerical competition feature. The previous dev-selected French
rank-distilled Student scored Pearson/CCC **.544/.491** versus its matching
direct rank Student's CCC **.501**; English selected no distilled Student.

## Interpretation and next evidence

Reconstructed private features are functions of the shared input. They cannot
recover information that was lost when the raw text or actual private view was
discarded; at most they alter regularization or representation. The oracle
private-view gains, especially English, show *potential* information in
features beyond the shared 22, but not that challenge GloVe or the unknown
target benefits. CCA/PLS's high cross-view correlations should not be confused
with Valence performance. The competition-trained imputer actually hurts
English external Pearson, and source transfer is weak.

The next meaningful evidence would be organizer-approved labeled validation
data, the precise target-generation specification and a legally usable exact
feature extractor. Without it, there is no justified new Valence submission
from this multi-view study. Keep v7 as the reference and leave Arousal alone.

Reproduce with:

```sh
.venv/bin/python -m felix_work.scripts.valence_distillation_study --lexicon-zip /tmp/NRC-VAD-Lexicon-v2.1.zip
.venv/bin/python -m felix_work.scripts.valence_multiview_study --lexicon-zip /tmp/NRC-VAD-Lexicon-v2.1.zip
.venv/bin/python -m unittest discover -s felix_work/tests -q
```

The NRC VAD archive is an external local dependency, not redistributed here.
All unrounded measurements, confidence intervals, column names and ablations
are in [`metrics.json`](metrics.json) and
[`../valence_distillation_study/metrics.json`](../valence_distillation_study/metrics.json).
