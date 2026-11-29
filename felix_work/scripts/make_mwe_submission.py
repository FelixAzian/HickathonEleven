"""Add a small NRC VAD multiword valence correction to the preserved v3 CSV.

The official lexicon zip is read locally and never copied into the repository.
This is an exploratory candidate, not a claim of hidden-target improvement.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from felix_work.scripts.evaluate_nrc_reference import load_lexicon
from felix_work.scripts.mwe_probe import (RESIDUAL_CAP, STRENGTH, apply_correction,
                               lexical_scores, load_phrases)
from felix_work.scripts.train_transfer import ROOT
from src.config import TARGETS
from felix_work.weak_supervision_model import make_submission


ENGLISH_SOURCES = {"uk_commons", "us_congress"}


def build(zip_path, output_dir):
    v3 = pd.read_csv(ROOT / "felix_work/outputs/domain_transfer/submission_domain_combined.csv")
    sample = pd.read_csv(ROOT / "data/y_test_sample.csv", nrows=1)
    if list(v3.columns) != list(sample.columns) or list(v3.columns) != ["id", *TARGETS]:
        raise ValueError("Submission columns differ from the official template")
    if v3.id.duplicated().any():
        raise ValueError("Duplicate v3 IDs")
    words = load_lexicon(zip_path)
    phrases, max_len = load_phrases(zip_path)
    correction = np.zeros(len(v3))
    sources = np.empty(len(v3), dtype=object)
    offset = 0
    for chunk in pd.read_csv(ROOT / "data/x_test_final.csv",
                             usecols=["id", "source", "clean_text"],
                             chunksize=1000):
        end = offset + len(chunk)
        if end > len(v3) or not np.array_equal(chunk.id.to_numpy(), v3.id.iloc[offset:end].to_numpy()):
            raise ValueError("Challenge rows are not aligned with v3 IDs")
        sources[offset:end] = chunk.source.to_numpy()
        english = chunk.source.isin(ENGLISH_SOURCES)
        for local, text in zip(np.flatnonzero(english.to_numpy()),
                               chunk.loc[english, "clean_text"].fillna("")):
            correction[offset + local] = lexical_scores(text, words, phrases, max_len)[1][0]
        offset = end
        if offset % 50000 < len(chunk):
            print(f"{offset}/{len(v3)} rows", flush=True)
    if offset != len(v3):
        raise ValueError("Challenge row count differs from v3")
    if set(sources) != {"assemblee", "senat", *ENGLISH_SOURCES}:
        raise ValueError("Unexpected source values")
    result = v3.copy()
    target = TARGETS[0]
    audit = {"method": "v3 plus capped NRC VAD v2.1 multiword residual",
             "strength": STRENGTH, "residual_cap": RESIDUAL_CAP,
             "n_phrases": len(phrases), "sources": {}}
    for source in sorted(set(sources)):
        positions = np.flatnonzero(sources == source)
        old = v3[target].to_numpy()[positions]
        if source in ENGLISH_SOURCES:
            new = apply_correction(old, correction[positions])
            result.loc[positions, target] = new
        else:
            new = old
        audit["sources"][source] = {
            "rows": len(positions),
            "mean_abs_valence_change": float(np.mean(np.abs(new - old))),
            "valence_rank_correlation": float(np.corrcoef(new, old)[0, 1]),
            "mean_abs_raw_mwe_residual": float(np.mean(np.abs(correction[positions]))),
        }
    if not np.array_equal(result[TARGETS[1]].to_numpy(), v3[TARGETS[1]].to_numpy()):
        raise AssertionError("Arousal must remain exactly v3")
    submission = make_submission(result.id, result[list(TARGETS)].to_numpy(), v3)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "submission_mwe_v6.csv"
    submission.to_csv(path, index=False, float_format="%.9f")
    (output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(path, flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "felix_work/outputs/mwe_v6")
    args = parser.parse_args()
    build(args.lexicon_zip, args.output_dir)


if __name__ == "__main__":
    main()
