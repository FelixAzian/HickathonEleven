# Reweighting the domain model with independent human ratings

## Outcome after public evaluation

**Rejected. Do not use this candidate for the final score.** The user reported
public CCCs of 0.29 valence and 0.01 arousal for this candidate, versus 0.32
and 0.14 for v3. The external-transfer expectation below was wrong for the
competition targets. The v3 CSV in `../domain_transfer/` is the best observed
submission for both targets.

The audit found identical schema, IDs, ordering, and per-source prediction
means and standard deviations between v3 and this candidate. Only blend
shares changed. In French sources, arousal correlation with `nrc_A_mean`
fell from about 0.986 to 0.05-0.07, and correlation with v3 arousal was only
0.16-0.19. This large reordering may contribute to the score collapse, but
the public score provides no source-level ground truth. Do not tune more
weights against rounded public scores.

This experiment kept the v3 text models, the original challenge weak baseline,
and all row IDs unchanged. Only the source-language/target blend shares differ.
The organizer's target-generation method is unknown; no challenge labels were
used to select shares. This candidate did not improve the leaderboard.

## Why test the blend

The v3 shares (English V/A 0.40/0.35, French V/A 0.25/0.10) were conservative.
The challenge weak baseline is highly correlated with the supplied NRC word
means: 0.971-0.984 for valence and 0.988-0.993 for arousal across the four
sources. The official [NRC VAD v2.1 lexicon](https://saifmohammad.com/WebPages/nrc-vad.html)
therefore provides a reasonable *proxy* for the baseline in an external
weighting experiment, although it does not reproduce every weak-model detail.

## Controlled evaluation

Use 1,020 Canadian parliamentary clips with human text ratings, including 707
English and 313 French clips. For each of five outer folds, reserve whole dates
for testing. Split the remaining dates again for training and development.
Fit the same scratch TF-IDF/Ridge text model as v3 on training clips only.
Select a blend share from 0, 0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 1.0
using development CCC; evaluate on the untouched outer fold. Fit no pretrained
model. Bootstrap by date for the paired CCC difference against v3's fixed
share. These intervals describe this external corpus, not uncertainty in the
hidden leaderboard score.

| Language | Target | v3 share | Selected shares across folds | v3-proxy CCC | Selected CCC | Difference, 95% date-bootstrap CI |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| EN | Valence | 0.40 | .60, .75, .75, .75, .60 | 0.237 | 0.262 | +0.025 [0.013, 0.037] |
| EN | Arousal | 0.35 | .75, .75, .75, .75, 1.00 | 0.090 | 0.159 | +0.069 [0.053, 0.086] |
| FR | Valence | 0.25 | .50, .60, .60, .60, .60 | 0.198 | 0.221 | +0.023 [0.001, 0.043] |
| FR | Arousal | 0.10 | 1.00, 1.00, 1.00, .90, .90 | 0.015 | 0.092 | +0.077 [0.026, 0.123] |

The fixed candidate shares are EN 0.75/0.75 and FR 0.60/0.90 for V/A. The
French arousal share uses the lower of the two consistently selected high
weights. The French arousal evidence is less stable because only 313 French
clips exist and the target may rely on non-textual cues.

Two other ideas were rejected rather than silently added. Semantic chunking
lost to whole text on independent constructed EmoBank documents. A portable
regressor fitted to human labels using NRC statistics gave small gains on one
Canadian holdout, but its grouped five-fold blend was flat or worse across
both languages and targets. On 1,000 English challenge rows, the re-extracted
NRC means differ from the supplied features by about 0.008-0.011 on average,
so direct feature-space transfer would also have a measurable mismatch.

## Candidate and checks

The [rejected combined candidate](../domain_share_v2/submission_domain_combined.csv)
has exactly 372,812 rows, the official header and ID
order, unique IDs, finite values, and predictions in [0, 1]. The previous v3
submission remains untouched in `../domain_transfer/` and is the current
fallback for both targets.

Reproduce the evidence with
`.venv/bin/python -m felix_work.scripts.tune_domain_share --lexicon-zip /tmp/NRC-VAD-Lexicon-v2.1.zip`.
Rebuild the CSV with
`.venv/bin/python -m felix_work.scripts.make_domain_submission --output-dir felix_work/outputs/domain_share_v2 --shares-json felix_work/outputs/domain_share_study/shares.json`.
The lexicon zip is obtained separately from its publisher and is not copied
into this repository. Do not interpret the external gains as a guarantee that
the candidate beats v3 on the competition's hidden labels.
