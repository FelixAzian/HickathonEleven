"""Create the English-only valence candidate justified by grouped external CV.

No pretrained model weights are used. The separately downloaded NRC VAD v2.1
lexicon is loaded at runtime and never written into the project.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from felix_work.scripts.make_domain_submission import blend_ranks, make_vectorizers, matrix
from felix_work.scripts.portable_vad_probe import load_lexicon, load_rated_clips
from felix_work.scripts.train_transfer import ROOT
from felix_work.scripts.valence_signal_study import EXPERIMENTS, extract_blocks


TARGET = "valence_chunks_weighted_mean"
AROUSAL = "arousal_chunks_weighted_mean"
SELECTED = EXPERIMENTS["text+all"]
SHARE = .25


def fit_numeric(blocks):
    scalers, arrays = {}, []
    for name in SELECTED:
        values = blocks[name]
        scaler = StandardScaler().fit(values)
        scalers[name] = scaler
        arrays.append(np.clip(scaler.transform(values), -5, 5) *
                      (0.5 / np.sqrt(values.shape[1])))
    return scalers, np.hstack(arrays)


def transform_numeric(blocks, scalers):
    return np.hstack([
        np.clip(scalers[name].transform(blocks[name]), -5, 5) *
        (0.5 / np.sqrt(blocks[name].shape[1]))
        for name in SELECTED
    ])


def train(lexicon):
    frame = load_rated_clips().query("language == 'en'").reset_index(drop=True)
    vectorizers = make_vectorizers(frame.text, {"word", "char"})
    numeric_blocks = extract_blocks(frame, lexicon, SELECTED)
    scalers, numeric = fit_numeric(numeric_blocks)
    text = matrix(vectorizers, frame.text, "both")
    model = Ridge(alpha=.1, solver="lsqr").fit(
        hstack([text, csr_matrix(numeric)], format="csr"), frame.valence)
    return vectorizers, scalers, model, len(frame)


def build(lexicon_path, output_dir, batch_size=1500):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    evidence = json.loads((ROOT / "felix_work/outputs/valence_signal_study/metrics.json").read_text())
    english = evidence["grouped_cv"]["en"]["text_all_blend_25"]
    if english["delta_pearson_proxy_group_ci95"][0] <= 0:
        raise ValueError("Grouped validation does not support this candidate")
    lexicon = load_lexicon(lexicon_path)
    vectorizers, scalers, model, n_train = train(lexicon)
    x_test = pd.read_csv(ROOT / "data/x_test_final.csv", usecols=["id", "source", "clean_text"])
    v7 = pd.read_csv(ROOT / "felix_work/outputs/calibration_v7/submission_calibrated_v7.csv")
    sample = pd.read_csv(ROOT / "data/y_test_sample.csv", nrows=1)
    if list(v7.columns) != ["id", TARGET, AROUSAL] or list(sample.columns) != list(v7.columns):
        raise ValueError("Submission schema mismatch")
    if len(x_test) != len(v7) or not x_test.id.equals(v7.id) or v7.id.duplicated().any():
        raise ValueError("Submission ID/order mismatch")
    if set(x_test.source) != {"assemblee", "senat", "uk_commons", "us_congress"}:
        raise ValueError("Unknown source")
    output = v7.copy()
    audit = {"external_train_rows": n_train, "blend_share": SHARE,
             "changed_targets": [TARGET], "sources": {}}
    for source in ("uk_commons", "us_congress"):
        indices = np.flatnonzero(x_test.source.to_numpy() == source)
        predicted = np.empty(len(indices), dtype=float)
        for start in range(0, len(indices), batch_size):
            local = indices[start:start + batch_size]
            text = x_test.iloc[local].clean_text.fillna("").astype(str).tolist()
            frame = pd.DataFrame({"english": text, "text": text})
            blocks = extract_blocks(frame, lexicon, SELECTED)
            numeric = transform_numeric(blocks, scalers)
            text_matrix = matrix(vectorizers, text, "both")
            values = model.predict(hstack([text_matrix, csr_matrix(numeric)], format="csr"))
            predicted[start:start + len(local)] = values
        baseline = v7.iloc[indices][TARGET].to_numpy()
        blended = blend_ranks(baseline, predicted, SHARE)
        output.iloc[indices, output.columns.get_loc(TARGET)] = blended
        audit["sources"][source] = {
            "rows": len(indices), "baseline_mean": float(baseline.mean()),
            "candidate_mean": float(blended.mean()), "baseline_std": float(baseline.std()),
            "candidate_std": float(blended.std()),
            "pearson_with_v7": float(np.corrcoef(baseline, blended)[0, 1]),
            "clipped_fraction": float(np.mean((blended <= 0) | (blended >= 1))),
        }
        print(source, len(indices), "rows", flush=True)
    for source in ("assemblee", "senat"):
        indices = x_test.source.eq(source).to_numpy()
        if not np.array_equal(output.loc[indices, TARGET], v7.loc[indices, TARGET]):
            raise AssertionError("French valence changed")
    if not np.array_equal(output[AROUSAL].to_numpy(), v7[AROUSAL].to_numpy()):
        raise AssertionError("Arousal changed")
    if not np.isfinite(output[[TARGET, AROUSAL]].to_numpy()).all():
        raise AssertionError("Non-finite prediction")
    if not output[[TARGET, AROUSAL]].apply(lambda c: c.between(0, 1).all()).all():
        raise AssertionError("Prediction outside [0,1]")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "submission_valence_signal_v8.csv"
    output.to_csv(path, index=False, float_format="%.9f")
    check = pd.read_csv(path)
    if not check.id.equals(v7.id) or not np.array_equal(check[AROUSAL], v7[AROUSAL]):
        raise AssertionError("Serialized CSV changed IDs or Arousal")
    (output_dir / "submission_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "felix_work/outputs/valence_signal_study")
    parser.add_argument("--batch-size", type=int, default=1500)
    args = parser.parse_args()
    build(args.lexicon_zip, args.output_dir, args.batch_size)


if __name__ == "__main__":
    main()
