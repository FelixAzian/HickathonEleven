# Public-score audit after v5

The screenshots supplied by the team show the following rounded interim CCCs.
The official evaluation subset and labels are unavailable.

| Run | Valence | Arousal |
| --- | ---: | ---: |
| v2 weak supervision | 0.28 | 0.12 |
| v3 domain transfer | **0.32** | **0.14** |
| v5 increased transfer share | 0.29 | 0.01 |

## What changed

The three local CSVs have the same 372,812 IDs, in the same order, and the
same two target columns. On the full test set, their marginal means and
standard deviations agree to about 1e-11 because the rank blend restores the
baseline moments. For v3, the means are 0.563071 (V) and 0.460356 (A), and
the standard deviations are 0.065295 (V) and 0.050430 (A).

| Target | corr(v2,v3) | corr(v3,v5) | Implication |
| --- | ---: | ---: | --- |
| Valence | 0.936 | 0.857 | v5 changes rankings moderately |
| Arousal | 0.965 | 0.338 | v5 changes rankings radically |

On the French rows, corr(v3,v5) for arousal is only 0.190 in `assemblee`
and 0.159 in `senat`. Corr(prediction, `nrc_A_mean`) falls from approximately
0.986 in v3 to 0.05-0.07 in v5. The increased external-model share replaced
most of the lexical ordering without improving the competition target. These
statistics do **not** identify which source caused the public-score drop.

For CCC, equal prediction means and variances make the score difference depend
on covariance with the hidden target. Since the equal-moment check is on all
test rows rather than the unknown interim subset, this is a strong diagnostic,
not an exact decomposition of the leaderboard score. The score decrease is
consistent with misaligned rankings, not an ID or header error.

## Can existing runs be combined?

As a diagnostic only, suppose the full-set correlations above hold on the
interim subset and the rounded CCCs are exact. For equal-moment predictions
`a` and `b`, normalizing their convex mixture back to the same standard
deviation gives the approximate CCC

```
((1-t) * CCC(a) + t * CCC(b)) /
sqrt((1-t)^2 + t^2 + 2*r*t*(1-t)),  r = corr(a,b).
```

Under those assumptions, adding v5 to v3 gives an estimated maximum valence
gain of only about 0.0015 at `t` around 0.18; adding v2 gives none. Adding
either v2 or v5 to v3 gives no estimated arousal gain. The valence estimate is
smaller than the leaderboard's 0.01 display resolution and is sensitive to
unknown subset correlations and score rounding. It is **not** evidence for a
new submission, nor a reliable way to tune shares.

## Decision

- Preserve v3 as the best observed local file for both targets:
  `../domain_transfer/submission_domain_combined.csv`.
- Reject v5. Do not optimize further against the rounded public scores.
- The Canadian human emotion labels validated emotion transfer on a different
  task, not the organizers' `*_chunks_weighted_mean` targets. Their failure to
  predict v5 performance is evidence of target/domain mismatch, not evidence
  for a particular chunk size or weighting scheme.
- `data/x_test_final.csv` does include the original speech in `clean_text`.
  Chunking is technically possible; the missing information is the official
  chunk/weight/annotation recipe and matching labels for validation.
- A substantial, defensible improvement needs either target-generation code
  or a legitimately labeled validation sample with the organizer's actual
  target definitions. Without either, new feature engineering or chunking can
  be explored but cannot be demonstrated to improve the hidden CCC.
