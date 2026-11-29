"""Measure whether NRC VAD multiword entries add signal beyond unigram means."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from felix_work.scripts.evaluate_nrc_reference import TOKENS, load_lexicon
from felix_work.scripts.make_domain_submission import blend_ranks
from felix_work.scripts.portable_vad_probe import bootstrap_delta, load_rated_clips
from felix_work.scripts.train_transfer import ROOT, ccc, group_split, load_emobank


MEMBER = "NRC-VAD-Lexicon-v2.1/MWE/mwe-NRC-VAD-Lexicon-v2.1.txt"
STRENGTH = 0.25
RESIDUAL_CAP = 0.08


def apply_correction(original, correction):
    bounded = np.clip(correction, -RESIDUAL_CAP, RESIDUAL_CAP)
    shifted = original + STRENGTH * bounded
    if shifted.std() < 1e-12:
        return original.copy()
    return np.clip(original.mean() + original.std() *
                   (shifted - shifted.mean()) / shifted.std(), 0, 1)


def load_phrases(path):
    with zipfile.ZipFile(path) as archive:
        frame = pd.read_csv(io.BytesIO(archive.read(MEMBER)), sep="\t")
    phrases = {}
    for row in frame.itertuples(index=False):
        term = str(row.term).lower()
        tokens = tuple(TOKENS.findall(term))
        if len(tokens) < 2 or " ".join(tokens) != term:
            continue
        phrases[tokens] = np.array([(row.valence + 1) / 2,
                                    (row.arousal + 1) / 2], dtype=float)
    return phrases, max(map(len, phrases))


def lexical_scores(text, words, phrases, max_len):
    tokens = TOKENS.findall(str(text).lower())
    values = np.asarray([words[token] for token in tokens if token in words])
    mean = values.mean(axis=0) if len(values) else np.array([0.5, 0.5])
    residual = np.zeros(2)
    matched = 0
    position = 0
    while position < len(tokens):
        found = False
        for length in range(min(max_len, len(tokens) - position), 1, -1):
            phrase = phrases.get(tuple(tokens[position:position + length]))
            if phrase is None:
                continue
            constituent = [words[token] for token in tokens[position:position + length]
                           if token in words]
            if constituent:
                residual += length * (phrase - np.mean(constituent, axis=0))
                matched += length
            position += length
            found = True
            break
        if not found:
            position += 1
    correction = residual / max(len(values), 1)
    return mean, correction, matched / max(len(tokens), 1)


def run(zip_path):
    words = load_lexicon(zip_path)
    phrases, max_len = load_phrases(zip_path)
    clips = load_rated_clips()
    en = clips.loc[clips.language.eq("en")].reset_index(drop=True)
    result = {"n_phrases": len(phrases), "datasets": {}}
    for name, frame in (("canadian_en", en), ("emobank", load_emobank())):
        result["datasets"][name] = evaluate(frame, words, phrases, max_len)
    _, _, test = group_split(en)
    scores = [lexical_scores(text, words, phrases, max_len) for text in en.iloc[test].text]
    baseline = np.array([item[0][0] for item in scores])
    correction = np.array([item[1][0] for item in scores])
    report = json.loads((ROOT / "felix_work/outputs/domain_transfer/metrics.json").read_text())
    adapted = np.asarray(report["en"]["selected"]["valence"]["test_predictions"])
    truth = en.iloc[test].valence.to_numpy()
    old = blend_ranks(baseline, adapted, .40)
    changed = apply_correction(old, correction)
    result["canadian_heldout_v3_valence"] = {
        "n": len(test), "old_ccc": ccc(truth, old),
        "mwe_ccc": ccc(truth, changed),
        "gain_by_date": bootstrap_delta(truth, old, changed,
                                         en.iloc[test].group.to_numpy()),
    }
    return result


def evaluate(frame, words, phrases, max_len):
    scores = [lexical_scores(text, words, phrases, max_len) for text in frame.text]
    mean = np.array([item[0] for item in scores])
    correction = np.array([item[1] for item in scores])
    coverage = np.array([item[2] for item in scores])
    result = {"n": len(frame),
              "phrase_token_coverage_mean": float(coverage.mean()),
              "phrase_token_coverage_median": float(np.median(coverage)),
              "correction_abs_mean": np.abs(correction).mean(axis=0).tolist(),
              "targets": {}}
    for col, target in enumerate(("valence", "arousal")):
        y = frame[target].to_numpy()
        result["targets"][target] = {
            "unigram_pearson": float(np.corrcoef(y, mean[:, col])[0, 1]),
            "correction_partial_pearson": float(np.corrcoef(
                y - np.polyval(np.polyfit(mean[:, col], y, 1), mean[:, col]),
                correction[:, col] - np.polyval(
                    np.polyfit(mean[:, col], correction[:, col], 1), mean[:, col]))[0, 1]),
            "by_strength": {str(strength): {
                "pearson": float(np.corrcoef(y, mean[:, col] + strength * correction[:, col])[0, 1]),
                "ccc": ccc(y, mean[:, col] + strength * correction[:, col]),
            } for strength in (0, 0.5, 1, 2)},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/mwe_probe/metrics.json")
    args = parser.parse_args()
    result = run(args.lexicon_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
