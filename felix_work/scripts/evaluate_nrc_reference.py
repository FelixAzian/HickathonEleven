"""Compare the domain model with official NRC VAD v2.1 lexical means.

Download the lexicon separately from its official page. It is deliberately not
copied into this repository because its terms prohibit redistribution.
"""

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from felix_work.scripts.domain_transfer import load_parliament
from felix_work.scripts.make_domain_submission import SHARES, blend_ranks
from felix_work.scripts.train_transfer import ROOT, ccc, group_split, metrics


LEXICON_MEMBER = "NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt"
TOKENS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def load_lexicon(path):
    with zipfile.ZipFile(path) as archive:
        table = pd.read_csv(io.BytesIO(archive.read(LEXICON_MEMBER)), sep="\t")
    table = table.drop_duplicates("term").set_index("term")
    return {term: ((float(row.valence) + 1) / 2,
                   (float(row.arousal) + 1) / 2)
            for term, row in table.iterrows()}


def lexical_mean(text, lexicon):
    matches = [lexicon[word] for word in TOKENS.findall(text.lower()) if word in lexicon]
    return np.mean(matches, axis=0) if matches else np.array([0.5, 0.5])


def evaluate(zip_path, metrics_path, n_bootstrap=2000):
    report = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    lexicon = load_lexicon(zip_path)
    corpus = load_parliament()
    clips = pd.read_csv(ROOT / "external/emotionTranscripts/hansardExtractedVideoTranscripts.csv")
    ratings = pd.read_csv(ROOT / "external/emotionTranscripts/fullCodingData.csv")
    full = clips.merge(ratings, left_on="ID_main", right_on="Video", validate="one_to_one")
    full["language"] = np.where(full.French.eq(1), "fr", "en")
    full = full.dropna(subset=["english", "floor"])
    rng = np.random.default_rng(2027)
    output = {
        "reference": "NRC VAD v2.1 unigrams, rescaled from [-1,1] to [0,1]",
        "tokenization": "Approximate ASCII word regex; not the organizer's feature extractor",
        "french_reference": "English translations of French Canadian clips",
        "hidden_target_improvement_proven": False,
        "languages": {},
    }
    for language in ("en", "fr"):
        frame = corpus.query("language == @language").reset_index(drop=True)
        rows = full.loc[full.language.eq(language)].reset_index(drop=True)
        assert len(rows) == len(frame)
        assert (rows.Date.to_numpy() == frame.group.to_numpy()).all()
        _, _, test = group_split(frame)
        reference = np.asarray([lexical_mean(text, lexicon)
                                for text in rows.iloc[test].english])
        targets = {}
        for col, target in enumerate(("valence", "arousal")):
            y = np.asarray(report[language]["test_labels"][target])
            adapted = np.asarray(report[language]["selected"][target]["test_predictions"])
            baseline = reference[:, col]
            share = SHARES[language][target]
            mixed = blend_ranks(baseline, adapted, share)
            deltas = []
            for _ in range(n_bootstrap):
                indices = rng.integers(0, len(y), len(y))
                base_score = ccc(y[indices], baseline[indices])
                new_score = ccc(y[indices],
                                blend_ranks(baseline[indices], adapted[indices], share))
                deltas.append(new_score - base_score)
            targets[target] = {
                "n": len(y), "share": share,
                "nrc_lexical": metrics(y, baseline),
                "domain_model": metrics(y, adapted),
                "blend_with_nrc": metrics(y, mixed),
                "blend_ccc_gain_bootstrap_95pct": np.quantile(deltas, [.025, .975]).tolist(),
            }
        output["languages"][language] = targets
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexicon-zip", type=Path, required=True)
    parser.add_argument("--metrics", type=Path,
                        default=ROOT / "felix_work/outputs/domain_transfer/metrics.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "felix_work/outputs/domain_transfer/nrc_reference.json")
    args = parser.parse_args()
    result = evaluate(args.lexicon_zip, args.metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for language, targets in result["languages"].items():
        print(language, {target: {
            "nrc_ccc": round(values["nrc_lexical"]["ccc"], 3),
            "blend_ccc": round(values["blend_with_nrc"]["ccc"], 3),
            "domain_ccc": round(values["domain_model"]["ccc"], 3),
        } for target, values in targets.items()})
    print(args.output)


if __name__ == "__main__":
    main()
