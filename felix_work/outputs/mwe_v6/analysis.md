# v6: conservative NRC multiword valence experiment

## Submission

Use `submission_mwe_v6.csv` for a **Valence** experiment. It has the official
three-column format and 372,812 IDs in the original order. The arousal column
is byte-for-byte identical to the v3 numerical values; this file cannot
improve the Arousal score. French valence is also unchanged from v3.

## Change from v3

The supplied NRC features summarize unigram word scores. The official NRC VAD
v2.1 lexicon also contains multiword-expression (MWE) scores. On English
`clean_text`, find non-overlapping longest MWE matches (2-3 words), compute
each MWE's valence minus the mean valence of its constituent unigrams, weight
that residual by phrase length, and divide by the number of lexicon-matched
unigrams. Add 0.25 times the residual, capped to [-0.08, 0.08], to v3 valence.
Restore the v3 mean and standard deviation separately for `uk_commons` and
`us_congress`. No pretrained model weights or hidden labels are used. The
lexicon zip stays outside this repository and is not redistributed.

This is genuinely different lexical information, but only a small adjustment:
mean absolute v3-to-v6 valence change is 0.00232 in UK Commons and 0.00211 in
US Congress. Rank correlations with v3 are 0.9970 and 0.9978, respectively.

## Evidence and limits

On 10,061 human-rated EmoBank sentences, the same capped correction raises
unigram-reference valence CCC from 0.3348 to 0.3375. On 142 held-out Canadian
parliamentary clips, applying it to the external v3 analogue raises CCC from
0.2255 to 0.2269. A date-bootstrap interval for the Canadian difference is
[-0.0032, 0.0056], so the gain is **not statistically established**. The
strength/cap were explored using these same external datasets, so this is an
exploratory comparison, not a pristine independent test.

The external labels are human text ratings, not the competition's unknown
`valence_chunks_weighted_mean` target. v5 already demonstrated that gains on
external emotion labels can fail on the leaderboard. Therefore this candidate
**might** improve v3 valence but has no proven hidden-target gain. It should
be submitted only as a single controlled valence experiment; keep v3 as the
fallback and do not replace it for Arousal.

## Reproduce and verify

```sh
.venv/bin/python -m felix_work.scripts.mwe_probe --lexicon-zip /path/to/NRC-VAD-Lexicon-v2.1.zip
.venv/bin/python -m felix_work.scripts.make_mwe_submission --lexicon-zip /path/to/NRC-VAD-Lexicon-v2.1.zip
.venv/bin/python -m unittest discover -s felix_work/tests -q
```

`audit.json` records per-source changes and confirms the candidate is a
small, targeted perturbation rather than another wholesale model-share shift.
