# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3 (see LICENSE at the repository root).
"""Does the NRC instrument track human valence/arousal ratings on non-parliamentary text?

    python opinion/validate_emobank.py

Uses EmoBank (Buechel & Hahn, 2017): ~10k English sentences rated 1-5 for V/A/D by humans.
Output: opinion/data/emobank_validation.csv
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import pearsonr, spearmanr

from common import DATA, EXTERNAL
from nrc import score_frame


def main() -> None:
    eb = pd.read_csv(EXTERNAL / "emobank.csv")
    meta = pd.read_csv(EXTERNAL / "emobank_meta.tsv", sep="\t")
    eb = eb.merge(meta[["id", "document", "category"]], on="id", how="left")
    s = score_frame(eb["text"]).add_prefix("nrc_")
    eb = pd.concat([eb, s], axis=1)
    eb = eb[eb["nrc_n_hits"] >= 2]  # a single matched word is too noisy
    rows = []
    for genre, g in [("all", eb), *eb.groupby("category")]:
        for dim in ["V", "A"]:
            rows.append({"genre": genre, "dim": dim, "n": len(g),
                         "pearson": pearsonr(g[f"nrc_{dim}"], g[dim])[0],
                         "spearman": spearmanr(g[f"nrc_{dim}"], g[dim])[0]})
    # Our analysis unit is a weekly MEAN over many texts: validate at the same level of
    # aggregation (documents with >= 10 sentences), where random word-level noise averages out.
    # NB: added after seeing the sentence-level result (protocol amendment, reported as such).
    # Intensity (sign-free emotionality): human |V - 3| vs lexicon |V - 0.5| (topics study, step 3)
    # same definition as the contest feature nrc_V_mean_abs_neutral: mean over words of |V - .5|
    eb["I"], eb["nrc_I"] = (eb["V"] - 3).abs(), eb["nrc_V_abs_neutral"]
    rows.append({"genre": "all", "dim": "I", "n": len(eb),
                 "pearson": pearsonr(eb["nrc_I"], eb["I"])[0], "spearman": spearmanr(eb["nrc_I"], eb["I"])[0]})
    docs = (eb.groupby("document").filter(lambda d: len(d) >= 10)
              .groupby("document")[["V", "A", "I", "nrc_V", "nrc_A", "nrc_I"]].mean())
    for dim in ["V", "A", "I"]:
        rows.append({"genre": "documents>=10", "dim": dim, "n": len(docs),
                     "pearson": pearsonr(docs[f"nrc_{dim}"], docs[dim])[0],
                     "spearman": spearmanr(docs[f"nrc_{dim}"], docs[dim])[0]})
    res = pd.DataFrame(rows)
    res.to_csv(DATA / "emobank_validation.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
