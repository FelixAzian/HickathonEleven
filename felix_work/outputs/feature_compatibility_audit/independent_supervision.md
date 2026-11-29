# Independent supervision: task definitions and experiment gate

## Rule and access boundary

Do not use Hugging Face for this project. The local contest rule explicitly
bans pretrained models; it does not name Hugging Face specifically, but the
user has raised a possible platform restriction. The original [CLARIN.SI
ParlaSent deposit](https://www.clarin.si/repository/xmlui/handle/11356/1868)
is an alternative source for the **human-annotated dataset**, distinct from
the pretrained ParlaSent classifier. No ParlaSent data or model was downloaded
or trained in this audit. External data use was confirmed by the user, but
dataset licensing and the contest's restrictions on hidden-data reconstruction
and unauthorized personal-data matching still apply.

## Annotation inventory

| Corpus | Unit and annotation | What it can supervise | What it cannot establish |
| --- | --- | --- | --- |
| [EmoBank](https://github.com/JULIELab/EmoBank) | English sentences, human writer/reader Valence-Arousal-Dominance ratings | Continuous affect head(s), with perspectives kept separate | Parliamentary affect or the competition's unknown chunk target |
| [Canadian emotion transcripts](https://github.com/ccochrane/emotionTranscripts) | Parliamentary clips with human text sentiment/activation and separate video ratings | Continuous parliamentary **text** sentiment head; existing untouched date-grouped check | Organizer target mechanism; video ratings must not be mixed with text ratings |
| [HanDeSeT](https://data.mendeley.com/datasets/xsvp45cbt4/2) | 1,251 UK speech-motion units over 129 debates; manual binary speech polarity **toward the motion**, plus a distinct vote-derived label | Auxiliary speech/motion-stance head using the manual label only | Continuous emotional Valence. Positive stance can use negative emotional language when the motion itself criticizes something; no direct 0/1-to-VAD conversion. See the [authors' analysis](https://aclanthology.org/anthology-files/pdf/L/L18/L18-1659.pdf) |
| [ParlaSent 1.0, CLARIN](https://www.clarin.si/repository/xmlui/handle/11356/1868) | 18,200 parliamentary **sentences** in seven files; six ordered human sentiment categories; UK English included | Auxiliary six-class or ordinal sentiment head | Continuous Valence. Mapping categories to 0..5 is an ordinal modelling convention, not an observed continuous emotion score |

ParlaSent's five training files each contain 2,600 sentences, annotated by two
people and reconciled. An additional UK English test file has 2,600 randomly
sampled sentences annotated by one trained annotator. The training sample is
**lexicon-enriched**; the UK test is randomly sampled, so naive test metrics
may differ substantially. The six classes distinguish fully negative/positive,
mixed negative/positive and neutral leaning negative/positive. The release
contains `document_id`, date and original splits; preserve document/debate
groups, and keep the UK test file untouched until evaluation. See the
[deposit](https://www.clarin.si/repository/xmlui/handle/11356/1868) and the
[dataset paper](https://aclanthology.org/2024.lrec-main.1393.pdf).

HanDeSeT provides both `manual speech` and `vote speech`; only the former is
human-annotated. Its `manual motion` is a separate polarity variable, not the
speech label. The sentiment is *directed at the motion*. Thus HanDeSeT may be
valuable for parliamentary rhetoric, but negative transfer to emotional
Valence is plausible. Use only text-compatible inputs available at competition
inference; speaker identity, vote, debate ID and motion labels must not become
competition predictors. The [original dataset](https://data.mendeley.com/datasets/xsvp45cbt4/2)
is CC BY 4.0. Do not align these records to competition rows.

## Conditional multi-task experiment

**Gate:** Do not train this experiment until the organizer's exact feature
extractor is available and its outputs match independent paired examples for
the chosen feature families. A model trained on the existing 22 approximate
features would repeat the established bottleneck.

When the gate is met, use one shared encoder that sees only mutually compatible
numerical features. All parameters start from scratch. Give each task its own
output head and loss:

- EmoBank: separate continuous writer/reader Valence heads (or explicitly
  choose one perspective), robust regression on the documented rating scale.
- Canadian: continuous human **text** sentiment head; freeze the previously
  used Canadian date holdout and create new grouped train/dev splits.
- HanDeSeT: binary cross-entropy on `manual speech` polarity; motion content
  may be used to analyze stance but must not enter a deployed feature path
  unless an equivalent competition feature exists.
- ParlaSent: six-class ordinal or categorical loss on reconciled training
  annotations; UK test uses its single human annotation for final evaluation.

Normalize each loss using **training data only**, balance batches or weights
so the larger corpus does not dominate, and avoid forcing all heads onto a
shared numerical scale. Use matching single-dataset encoders with the same
feature set and capacity as controls. Evaluate both target tasks and transfer:
EmoBank-to-Canadian continuous text sentiment, auxiliary-head gains on
Canadian, UK ParlaSent test ordinal accuracy/MAE, and HanDeSeT debate-held-out
balanced accuracy/F1. Report Pearson/CCC only for genuine continuous labels,
not for HanDeSeT binary labels or as a substitute for six-class evaluation.

For the main Valence hypothesis, pre-register the primary endpoint as
**Canadian text-sentiment Pearson and CCC on a fresh date-grouped holdout**, or
another new human-labelled parliamentary corpus with source-level grouping.
The old Canadian dates have been inspected repeatedly and are no longer a
pristine model-selection set. Compare multi-task against each single-task
control with identical features, frozen splits and confidence intervals.
Run an ablation removing each auxiliary head to test whether it genuinely adds
information. A gain on an auxiliary task alone does not justify a competition
submission. Even a genuine external gain is only transfer evidence until the
organizer target is specified or a same-target validation set is supplied.

## Current status

No exact paired feature examples, extraction code or compatible GloVe resource
are available. Therefore no multi-task fit, data download or new submission was
performed. v7/v8 and Arousal are unchanged.
