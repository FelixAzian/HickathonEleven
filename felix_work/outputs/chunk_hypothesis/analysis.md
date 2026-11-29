# Chunk-level target hypothesis: controlled tests

Date: 28 November 2026. These are experiments about a possible target-generation mechanism, not an identification of the organizers' method. No new submission was generated.

## Rules and data boundary

The local competition rules prohibit pretrained models, scraping, and reconstruction of hidden labels from public sources. They do not explicitly confirm that an externally labeled corpus may be used to train a submission model. EmoBank is distributed under CC-BY-SA 4.0; the Canadian replication repository does not state a license in its README. Both corpora were used only for local mechanism experiments. Models and the 64-dimensional LSA representation were fitted from scratch; no downloaded model weights were used. Transferring these models to a competition submission requires organizer clarification.

The supplied `y_test_sample.csv` has only zero placeholders. Neither the hidden targets nor the chunking and weighting code are available. The experiments do not infer them.

## Experiment 1: human-rated sentence documents

`scripts/chunk_hypothesis.py` joins EmoBank sentence ratings to the original document metadata, excludes the discontinuous SemEval pool, orders sentences by their recorded offsets, and assembles 939 non-overlapping short pseudo-documents (3, 6, 12, or 24 sentences). The reference target is the **token-weighted average of human sentence ratings**, scaled from 1-5 to 0-1. This is a constructed reference, not a competition label.

Original source documents, not sentences or pseudo-documents, determine the train/dev/test split: 80/27/27 documents and 457/251/231 pseudo-documents. TF-IDF, Ridge and LSA are fitted without test documents. Hyperparameter selection uses dev only. The semantic splitter uses adjacent LSA cosine similarity, an unsupervised transition threshold learned on training documents, and 40/100-token minimum/maximum preferences. It approximates topical transitions; it is not a validated discourse segmenter.

| Predictor on 231 held-out pseudo-documents | CCC valence | CCC arousal |
| --- | ---: | ---: |
| Document-trained Ridge on whole text | 0.246 | 0.295 |
| Sentence-trained Ridge on whole text | 0.473 | 0.385 |
| Fixed 60-token chunks, token weights | 0.457 | 0.359 |
| Individual sentences, token weights | 0.404 | 0.320 |
| LSA-transition chunks, token weights | 0.464 | 0.362 |
| LSA-transition chunks, emotional-magnitude weights | 0.479 | 0.371 |

The document-trained model sees far fewer labeled training examples than the sentence model, so the **same sentence-trained model on whole text** is the fairer direct-vs-chunk comparison. Compared with it, semantic/magnitude gains only +0.006 CCC in valence; a paired bootstrap by the 27 held-out source documents gives a 95% interval of [-0.024, +0.032]. It loses 0.014 in arousal, with interval [-0.062, +0.030]. No robust chunking advantage is established. Several variants were compared on this one test split; the intervals are not adjusted for that exploratory selection and should not be treated as confirmatory.

Token weighting is plausible, not universally best. Tokens here are regex word-or-punctuation units; words omit punctuation. In this construction, fixed chunks score 0.457/0.359 with token weighting, 0.456/0.360 with word weighting, 0.440/0.357 with uniform weighting, and 0.452/0.362 with a *term-coverage proxy*. For semantic chunks, token weights give 0.464/0.362, word weights 0.463/0.363, and magnitude weights 0.479/0.371. Term coverage is not a calibrated prediction confidence. Weighting comparisons are conditional on the constructed token-weighted reference.

The absolute difference between whole-text and sentence-aggregated predictions grows with log length: correlation 0.277 for valence and 0.324 for arousal across these pseudo-documents. This documents a discrepancy, not its cause.

## Experiment 2: surrogate on supplied 214 features

`scripts/challenge_surrogate.py` fits a word TF-IDF + Ridge teacher from scratch on 1,020 human-rated Canadian parliamentary transcript excerpts. It predicts each fixed 60-token chunk of 4,977 distinct, English-language rows from the supplied `sample_x_test.csv`; chunk scores are averaged with token weights. The resulting scores are **teacher predictions, not competition labels**. A held-out split by source and date leaves 3,735 rows for surrogate fitting and 1,242 for evaluation. French speeches are excluded because this English teacher has poor vocabulary coverage there.

| Surrogate using speech-level supplied features | CCC to teacher valence | CCC to teacher arousal |
| --- | ---: | ---: |
| NRC mean, coverage and length: linear | 0.115 | 0.267 |
| NRC moments + selected `ctx_*`: linear | 0.249 | 0.334 |
| NRC moments + selected `ctx_*`: nonlinear | 0.425 | 0.402 |
| Supplied GloVe 50 coordinates: nonlinear | 0.484 | 0.546 |
| Non-NRC features (A, D, F, G): nonlinear | 0.614 | 0.663 |
| All 214 supplied features: nonlinear | 0.630 | 0.664 |

These scores measure how well aggregate features reproduce one external teacher, on one held-out split. They do **not** estimate the true leaderboard CCC. Nevertheless, the ablation says that merely elaborating NRC is insufficient for this teacher; provided semantic and style features add more independent information.

The teacher's whole-text score differs from its chunk aggregate even though the final Ridge mapping is linear, because its TF-IDF normalization and text-to-feature transform are nonlinear. On the 4,977 sample speeches, the absolute gap correlates with log word count at 0.633/0.783 (valence/arousal); among the 2,663 multi-chunk speeches, it remains 0.436/0.751. Median gaps by increasing length quartile are 0, 0, 0.0218, 0.0378 for valence and 0, 0, 0.0256, 0.0595 for arousal. The first quartiles mostly contain one-chunk speeches, for which a zero gap is mechanical.

To test the proposed second-order correction directly, a separate nonlinear model predicts `chunk_score - whole_text_score` from aggregate features on training rows only:

| Corrected whole-text score | CCC to chunk teacher valence | CCC to chunk teacher arousal |
| --- | ---: | ---: |
| No correction | 0.958 | 0.807 |
| Length only | 0.956 | 0.961 |
| NRC moments and context | 0.964 | 0.963 |
| All 214 features | 0.971 | 0.974 |

For this teacher, length explains most of the arousal gap; moments contribute little beyond length. Valence gets a smaller improvement from moments and the broader feature set. This is not evidence that the hidden target uses the same correction. The observed gap could reflect normalization, text length, topic and model calibration rather than heterogeneous emotion itself.

## Decision

The target names are compatible with chunk-level aggregation, but do not reveal chunk boundaries, weights, labeling model, target scale, or whether source language or translation was used. External validation does not establish competition gains, and external-data permission is unresolved. Existing baselines are preserved and **no new CSV is recommended yet**. The next decisive inputs are the organizers' exact target definition and written clarification on external training data; ideally also an authorized labeled validation sample. Then the same chunk/whole and feature-block comparisons can be evaluated against actual CCC, separately for valence and arousal.

Reproduce with `.venv/bin/python scripts/chunk_hypothesis.py` and `.venv/bin/python scripts/challenge_surrogate.py`. Full numeric outputs are in `metrics.json` and `surrogate.json` beside this report.
