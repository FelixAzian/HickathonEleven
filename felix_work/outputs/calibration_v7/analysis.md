# v7: calibration-only experiment

## Public result reported by the team

Valence interim CCC: **0.51**, versus **0.32** for v3 (both displayed to two
decimals). This is an observed gain of about 0.19 on the public subset. Since
v7 preserves v3 rankings almost exactly, the result supports a substantial
calibration mismatch in v3. It does **not** reveal the hidden target mean or
variance, nor establish that EmoBank moments are optimal. The Arousal v7
result has not yet been reported. Preserve v7 as the best observed Valence
submission pending any new evidence.

## Question

Is v3's low CCC partly a scale/offset problem rather than only a ranking
problem? CCC penalizes a mismatch in mean or variance even when predictions
are well ordered. No competition labels or target distribution are available,
so this remains a hypothesis.

## Method

`submission_calibrated_v7.csv` has the official 372,812 IDs and both target
columns. For each target, take v3 predictions, standardize them **globally**,
then assign the mean and standard deviation of the corresponding 10,061
human-rated EmoBank sentence labels (rescaled to [0, 1]); clip to [0, 1].
No row-level rankings are intentionally changed, no new model is trained, and
the public leaderboard was not used to set the transformation.

| Target | v3 mean / SD | New mean / SD | Clipped share | corr(v3,v7) |
| --- | --- | --- | ---: | ---: |
| Valence | 0.5631 / 0.0653 | 0.4942 / 0.0872 | 0.0094% | 0.999992 |
| Arousal | 0.4604 / 0.0504 | 0.5104 / 0.0649 | 0.0005% | 0.999999 |

On the Canadian human-rated parliamentary holdout, an **unclipped** affine
transformation to these EmoBank moments would raise the external v3-analogue
CCC from 0.226 to 0.463 for English valence and 0.173 to 0.321 for French
valence. For arousal, it would raise English from 0.050 to 0.097 and French
from 0.032 to 0.053. These values follow directly from the saved holdout
means, variances and Pearson correlations; they are **not estimates of the
competition score**. The organizer's targets may have completely different
moments from either external corpus.

## Interpretation

This is a controlled test of calibration, not a proven improvement. If its
public CCC rises, the challenge target scale was closer to this prior than
v3's scale. If it falls, return to v3 and do not tune repeated affine
transformations to the rounded interim score. v6's multiword correction did
not visibly improve valence (both displayed 0.32), and v5's larger domain
model share failed. Neither outcome establishes the hidden target moments.

The combined CSV can be submitted independently to the Valence and Arousal
leaderboards. Keep `../domain_transfer/submission_domain_combined.csv` as the
known best submission until a new public result is observed.

## Reproduce

```sh
.venv/bin/python -m felix_work.scripts.calibrate_v3
.venv/bin/python -m unittest discover -s felix_work/tests -q
```
