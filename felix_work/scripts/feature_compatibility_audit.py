"""Audit the 192 not-yet-shared challenge features without fitting a model.

Only the competition's unlabeled training table is read. The official NRC VAD
archive is a separate local dependency and is never copied into outputs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from felix_work.scripts.evaluate_nrc_reference import TOKENS
from felix_work.scripts.portable_vad_probe import load_lexicon
from felix_work.scripts.train_transfer import ROOT
from felix_work.scripts.valence_signal_study import PORTABLE_NAMES


META = {"id", "clean_text", "date", "source"}
CATEGORIES = (
    "additional_implementation",
    "original_preprocessing_required",
    "embedding_resource_and_permission_required",
    "scientifically_justified_approximation",
    "not_reproducible_with_current_information",
)
DIRECT_TEXT_FEATURES = {
    "log_n_characters", "native_square_bracket_density",
    "native_quote_character_fraction", "native_nonascii_character_fraction",
    "native_digit_character_fraction", "native_char_punctuation_fraction",
    "native_end_question", "native_end_exclamation",
    "native_question_first_quarter", "native_exclamation_first_quarter",
    "native_question_last_quarter", "native_exclamation_last_quarter",
    "native_bracketed_stage_density", "native_punctuation_entropy",
}
HIGH_VALUE = {
    "en_positive_frame_density", "en_negative_frame_density",
    "en_confrontation_density", "en_cooperation_density",
    "native_positive_frame_density", "native_negative_frame_density",
    "native_contrast_density", "en_contrast_density",
    "ctx_negation_scope_positive_fraction", "ctx_negation_scope_negative_fraction",
    "ctx_extreme_negative_fraction", "ctx_extreme_positive_fraction",
    "ctx_mixed_valence_local_fraction", "ctx_emotional_first_last_gap",
}


def classify(name):
    if name.startswith("glove_mean_"):
        return (CATEGORIES[2], "Exact 50D checkpoint, vocabulary and token pooling are unknown; pretrained model use is barred unless organizers approve.",
                "Organizer-supplied exact extractor/checkpoint plus explicit permission.")
    if name == "ctx_high_arousal_fraction":
        return (CATEGORIES[0], "Matches the supplied nrc_A_fraction_above_060 on audited training rows; duplicate, not new information.",
                "Copy nrc_A_fraction_above_060 after checking the full training corpus.")
    if name in DIRECT_TEXT_FEATURES:
        return (CATEGORIES[0], "Formula is character-level or explicit regex in the dictionary; compatible cleaned text still needs checking.",
                "Implement the dictionary formula and audit against permitted training text.")
    if name.startswith("nrc_"):
        return (CATEGORIES[3], "NRC VAD v2.1 scores and formula are available, but English translation/tokenization differ from the local extractor.",
                "Implement formula; use original English translation/tokenizer for exact matching.")
    if name.startswith("ctx_"):
        return (CATEGORIES[1], "Exact cue lists, scope/token ordering, punctuation treatment and English translation are unavailable.",
                "Obtain the organizer's preprocessing/cue code and validate row by row.")
    if name.startswith("en_"):
        return (CATEGORIES[1], "Exact English translation, tokenizer and discourse cue lists are unavailable.",
                "Obtain translation/preprocessing code and cue lists.")
    if name.startswith("native_"):
        return (CATEGORIES[1], "Original-language word extraction or manually curated bilingual cue lists are unavailable.",
                "Obtain tokenizer/cue lists, then validate on permitted training text.")
    return (CATEGORIES[1], "The original cleaned-text tokenizer or sentence splitter is not available.",
            "Obtain exact preprocessing code or demonstrate row-level numerical equality.")


def priority(name):
    if name.startswith("glove_") or name in HIGH_VALUE:
        return "high"
    if name.startswith("nrc_V_") or (name.startswith("ctx_") and "valence" in name):
        return "high"
    if name.startswith(("nrc_A_", "nrc_D_", "en_", "native_", "ctx_")):
        return "medium"
    return "low"


def inventory(training_csv, dictionary_xlsx):
    schema = pd.read_csv(training_csv, nrows=0).columns.tolist()
    numeric = [name for name in schema if name not in META]
    shared = set(PORTABLE_NAMES)
    if len(numeric) != 214 or not shared <= set(numeric):
        raise ValueError("Training feature schema differs from the audited 214 columns")
    dictionary = pd.read_excel(dictionary_xlsx, sheet_name="English")
    details = dictionary.set_index("Exact column")
    rows = []
    for name in numeric:
        if name in shared:
            continue
        if name not in details.index:
            raise ValueError(f"Missing dictionary entry: {name}")
        category, reason, unlock = classify(name)
        row = details.loc[name]
        rows.append({"feature": name, "family": str(row["Family"]),
                     "category": category, "valence_priority": priority(name),
                     "dictionary_calculation": str(row["Calculation / normalization"]),
                     "resource": str(row["Text / resource"]),
                     "reason": reason, "unlock": unlock,
                     "exact_match_verified": False})
    result = pd.DataFrame(rows)
    if len(result) != 192 or result.feature.nunique() != 192:
        raise AssertionError("Each excluded feature must be classified once")
    if not set(result.category) <= set(CATEGORIES):
        raise AssertionError("Unknown audit category")
    return result


def nrc_statistics(text, lexicon):
    words = TOKENS.findall(str(text).lower())
    hits = np.array([lexicon[word] for word in words if word in lexicon], dtype=float)
    out = {"nrc_hit_count_log": float(np.log1p(len(hits))),
           "nrc_word_coverage": len(hits) / max(len(words), 1)}
    for axis, index in (("V", 0), ("A", 1), ("D", 2)):
        values = hits[:, index] if len(hits) else np.array([])
        pre = f"nrc_{axis}_"
        out.update({pre + "mean": float(np.mean(values)) if len(values) else .5,
                    pre + "std": float(np.std(values)) if len(values) else 0.,
                    pre + "min": float(np.min(values)) if len(values) else .5,
                    pre + "max": float(np.max(values)) if len(values) else .5,
                    pre + "median": float(np.median(values)) if len(values) else .5,
                    pre + "q10": float(np.quantile(values, .1)) if len(values) else .5,
                    pre + "q90": float(np.quantile(values, .9)) if len(values) else .5,
                    pre + "fraction_below_040": float(np.mean(values < .4)) if len(values) else 0.,
                    pre + "fraction_above_060": float(np.mean(values > .6)) if len(values) else 0.,
                    pre + "mean_abs_neutral": float(np.mean(np.abs(values - .5))) if len(values) else 0.})
    return out


def audit_training_rows(path, lexicon, max_per_source=60):
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    nrc_names = [name for name in columns if name.startswith("nrc_")]
    selected = ["source", "clean_text", "ctx_high_arousal_fraction", *nrc_names]
    samples = {"uk_commons": [], "us_congress": []}
    exact_duplicate_matches = 0
    duplicate_rows = 0
    for chunk in pd.read_csv(path, usecols=selected, chunksize=40000):
        left = chunk.ctx_high_arousal_fraction.to_numpy(float)
        right = chunk.nrc_A_fraction_above_060.to_numpy(float)
        exact_duplicate_matches += int(np.count_nonzero(left == right))
        duplicate_rows += len(chunk)
        for source in samples:
            remaining = max_per_source - len(samples[source])
            if remaining > 0:
                samples[source].extend(chunk.loc[chunk.source.eq(source)].head(remaining).to_dict("records"))
    comparisons = {}
    for source, rows in samples.items():
        calculated = [nrc_statistics(row["clean_text"], lexicon) for row in rows]
        comparisons[source] = {name: {
            "n": len(rows),
            "mae": float(np.mean([abs(row[name] - result[name])
                                   for row, result in zip(rows, calculated)])),
            "exact_fraction_1e-6": float(np.mean([abs(row[name] - result[name]) < 1e-6
                                                  for row, result in zip(rows, calculated)]))}
            for name in nrc_names}
    return {"duplicate_checked_rows": duplicate_rows,
            "ctx_high_arousal_exact_duplicate_fraction": exact_duplicate_matches / duplicate_rows,
            "nrc_probe": comparisons,
            "probe_warning": "NRC probe uses original English clean_text and an approximate regex tokenizer; French rows need unavailable English translations."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "felix_work/outputs/feature_compatibility_audit")
    args = parser.parse_args()
    table = inventory(ROOT / "data/x_train_final.csv", ROOT / "data/Features_dictionary_EN_FR.xlsx")
    lexicon = load_lexicon(args.lexicon_zip)
    probe = audit_training_rows(ROOT / "data/x_train_final.csv", lexicon)
    if probe["ctx_high_arousal_exact_duplicate_fraction"] == 1.0:
        table.loc[table.feature.eq("ctx_high_arousal_fraction"), "exact_match_verified"] = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "excluded_features.csv", index=False)
    summary = {"excluded_count": len(table),
               "categories": table.category.value_counts().reindex(CATEGORIES, fill_value=0).to_dict(),
               "priority": table.valence_priority.value_counts().to_dict(),
               "training_probe": probe,
               "scope": "Competition TRAIN only; no test data, hidden targets or model training."}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(args.output_dir)


if __name__ == "__main__":
    main()
