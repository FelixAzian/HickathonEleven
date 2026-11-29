"""Choose NRC/domain blend shares using human labels and grouped outer folds."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from felix_work.scripts.evaluate_nrc_reference import lexical_mean, load_lexicon
from felix_work.scripts.make_domain_submission import SHARES, blend_ranks, fit_models, matrix
from felix_work.scripts.portable_vad_probe import bootstrap_delta, load_rated_clips
from felix_work.scripts.train_transfer import ROOT, TARGETS, ccc, metrics


SHARE_GRID = (0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0)


def run(zip_path):
    frame = load_rated_clips()
    lexicon = load_lexicon(zip_path)
    lexical = np.asarray([lexical_mean(text, lexicon) for text in frame.english])
    output = {language: {target: {"indices": [], "old": [], "selected": [],
                                 "full_text": [], "share_by_fold": []}
                         for target in TARGETS}
              for language in ("en", "fr")}
    for fold, (train_dev, test) in enumerate(
        GroupKFold(n_splits=5).split(frame, groups=frame.group)
    ):
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=6026 + fold)
        tr, dv = next(splitter.split(frame.iloc[train_dev], groups=frame.iloc[train_dev].group))
        train, dev = train_dev[tr], train_dev[dv]
        for language in ("en", "fr"):
            train_lang = train[frame.iloc[train].language.to_numpy() == language]
            dev_lang = dev[frame.iloc[dev].language.to_numpy() == language]
            test_lang = test[frame.iloc[test].language.to_numpy() == language]
            vectorizers, models = fit_models(frame.iloc[train_lang], language)
            for col, target in enumerate(TARGETS):
                kind, model = models[target]
                def predict(indices):
                    return model.predict(matrix(vectorizers, frame.iloc[indices].text, kind))
                dev_text, test_text = predict(dev_lang), predict(test_lang)
                dev_base, test_base = lexical[dev_lang, col], lexical[test_lang, col]
                y_dev = frame.iloc[dev_lang][target].to_numpy()
                scores = {s: ccc(y_dev, blend_ranks(dev_base, dev_text, s))
                          for s in SHARE_GRID}
                selected = max(SHARE_GRID, key=lambda s: scores[s])
                old = SHARES[language][target]
                record = output[language][target]
                record["indices"].extend(test_lang.tolist())
                record["old"].extend(blend_ranks(test_base, test_text, old).tolist())
                record["selected"].extend(blend_ranks(test_base, test_text, selected).tolist())
                record["full_text"].extend(test_text.tolist())
                record["share_by_fold"].append(selected)
    report = {"scope": "Canadian parliamentary human text ratings, grouped 5-fold by date",
              "baseline_proxy": "NRC v2.1 lexical mean, not exact challenge weak baseline",
              "share_grid": SHARE_GRID, "source": {}}
    for language, by_target in output.items():
        report["source"][language] = {}
        for target, record in by_target.items():
            indices = np.asarray(record["indices"], dtype=int)
            truth = frame.iloc[indices][target].to_numpy()
            old = np.asarray(record["old"])
            new = np.asarray(record["selected"])
            report["source"][language][target] = {
                "n": len(indices), "old_share": SHARES[language][target],
                "selected_shares": record["share_by_fold"],
                "median_selected_share": float(np.median(record["share_by_fold"])),
                "old": metrics(truth, old), "selected": metrics(truth, new),
                "full_text": metrics(truth, record["full_text"]),
                "gain": bootstrap_delta(truth, old, new,
                                         frame.iloc[indices].group.to_numpy()),
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/domain_share_study/metrics.json")
    args = parser.parse_args()
    report = run(args.lexicon_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for language, targets in report["source"].items():
        for target, values in targets.items():
            print(language, target, "old", round(values["old"]["ccc"], 3),
                  "selected", round(values["selected"]["ccc"], 3),
                  "shares", values["selected_shares"], flush=True)
    print(args.output)


if __name__ == "__main__":
    main()
