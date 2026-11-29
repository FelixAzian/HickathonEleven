# Protocol for numerical feature compatibility

**Status: blocked until organizer-provided paired, non-test examples and an
extractor are available.** These are test specifications, not claims that any
feature family has been reproduced. Do not use hidden labels, competition test
rows, or record matching to public parliamentary sources.

## Paired input contract

Each approved example should have an opaque sample ID, original cleaned text,
source language and, when used by the official pipeline, the English text
after translation. The reference table should contain the same IDs and all
214 official feature values. Store the organizer's extractor version, NRC file
hash, GloVe file hash **only if use is authorized**, and dependency versions.
The sample should include English/French, short/long, punctuation, negation,
intensifiers, no NRC matches, zero known GloVe words and missing text cases.
Keep sample IDs unrelated to competition IDs.

## Test procedure

1. Run the supplied extractor on the paired texts without fitting on the
   sample. Check one-to-one ID alignment, row counts, 214 exact column names,
   finite outputs, dtypes and documented missing defaults. Fail on missing or
   extra columns; never silently fill an entire family with zeros.
2. For each column compute maximum absolute error, mean absolute error,
   fraction within absolute tolerance 1e-8 plus relative tolerance 1e-6,
   and number of non-finite/disagreeing rows. For flags/counts, require exact
   equality. These tolerances are provisional until the organizer documents
   CSV precision. Report by family A/B/D/F/G/H and by language/edge case.
3. Assert **all rows and columns pass** before declaring a feature family
   compatible. Compare with a freshly held-out paired batch after any fix;
   do not tune formulas only to the published examples. Preserve a small
   counterexample table locally, excluding personal data when possible.
4. NRC: verify hit counts, coverage, neutral fallbacks, every V/A/D mean,
   population variance/standard deviation, quantile convention and threshold
   strictness. Test contractions, repeated words and words without lexicon
   entries. Current regex recreation fails even `nrc_V_mean` on many English
   rows; do not relabel it exact until this passes.
5. GloVe: only after explicit written permission, verify exact checkpoint and
   vector coordinates, OOV exclusion, all-zero behavior, pooling denominator,
   casing and translated French texts. A high cosine similarity is
   insufficient; require coordinate-wise matching on paired examples.
6. Native/English cues and context: verify cue lists, word boundaries, scope
   length and overlap, punctuation position, negation precedence, and
   no-hit defaults. Include assertions for known relationships such as
   `ctx_high_arousal_fraction == nrc_A_fraction_above_060`.
7. Structural features: verify cleaner, word/sentence splitter, Unicode and
   punctuation conventions. Treat derived ratios as incompatible if their
   denominators differ even when numerators appear correct.

The current [`excluded_features.csv`](excluded_features.csv) lists all 192
feature-specific prerequisites. A family passing on the paired sample is
**numerically validated on that sample**, not proof of identical extraction
on all external genres. Record the extractor hashes and rerun tests on each
change. Only passed columns may enter the proposed multi-task study.
