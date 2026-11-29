"""Test CCC calibration of v3 using independent EmoBank V/A moments.

This preserves the v3 ordering except where clipping creates ties. It does not
use hidden contest labels or change the underlying rank model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from felix_work.scripts.train_transfer import ROOT, load_emobank
from src.config import TARGETS
from felix_work.weak_supervision_model import make_submission


def calibrate(values, target_mean, target_std):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or values.std() < 1e-12:
        raise ValueError("Predictions must be finite and nonconstant")
    if not 0 < target_mean < 1 or not 0 < target_std < 1:
        raise ValueError("Invalid target moments")
    return np.clip(target_mean + target_std *
                   (values - values.mean()) / values.std(), 0, 1)


def build(output_dir):
    v3 = pd.read_csv(ROOT / "felix_work/outputs/domain_transfer/submission_domain_combined.csv")
    sample = pd.read_csv(ROOT / "data/y_test_sample.csv", nrows=1)
    if list(v3.columns) != ["id", *TARGETS] or list(sample.columns) != list(v3.columns):
        raise ValueError("Submission does not match the official template")
    if v3.id.duplicated().any():
        raise ValueError("Duplicate IDs")
    emobank = load_emobank()
    result = v3.copy()
    audit = {"reference": "EmoBank human sentence V/A ratings, rescaled to [0, 1]",
             "method": "Global affine mean/std calibration followed by [0, 1] clipping",
             "targets": {}}
    for name, column in zip(("valence", "arousal"), TARGETS):
        target_mean = float(emobank[name].mean())
        target_std = float(emobank[name].std(ddof=0))
        original = v3[column].to_numpy()
        raw = target_mean + target_std * (original - original.mean()) / original.std()
        changed = calibrate(original, target_mean, target_std)
        result[column] = changed
        audit["targets"][name] = {
            "reference_mean": target_mean, "reference_std": target_std,
            "v3_mean": float(original.mean()), "v3_std": float(original.std()),
            "calibrated_mean": float(changed.mean()),
            "calibrated_std": float(changed.std()),
            "clipped_fraction": float(np.mean((raw < 0) | (raw > 1))),
            "pearson_with_v3": float(np.corrcoef(original, changed)[0, 1]),
        }
    submission = make_submission(result.id, result[list(TARGETS)].to_numpy(), v3)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "submission_calibrated_v7.csv"
    submission.to_csv(path, index=False, float_format="%.9f")
    (output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "felix_work/outputs/calibration_v7")
    args = parser.parse_args()
    build(args.output_dir)


if __name__ == "__main__":
    main()
