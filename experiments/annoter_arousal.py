import argparse
import csv
import random
from pathlib import Path

import polars as pl


DATA = Path(__file__).resolve().parents[1] / "data"
PAIRES = DATA / "arousal_30_paires.csv"
CHOIX = {"a": "A", "b": "B", "e": "ÉGAL", "i": "INCERTAIN"}


def preparer():
    rng = random.Random(1407)
    colonnes = ["id", "source", "clean_text", "log_n_sentences", "log_n_words", "nrc_A_mean"]
    pool = (
        pl.scan_csv(DATA / "x_train_final.csv", infer_schema=False)
        .select(colonnes)
        .with_columns(pl.col("log_n_sentences", "log_n_words", "nrc_A_mean").cast(pl.Float64))
        .filter(
            (pl.col("log_n_sentences").exp() - 1).round() <= 4,
            (pl.col("log_n_words").exp() - 1).is_between(8, 46),
            pl.col("clean_text").str.strip_chars().str.contains(r"[.!?]$"),
        )
        .with_columns(pl.col("clean_text").str.extract_all(r"[^.!?\n]+[.!?]+").alias("passage"))
        .explode("passage")
        .with_columns(pl.col("passage").str.strip_chars().alias("clean_text"))
        .with_columns(pl.col("clean_text").str.count_matches(r"\p{L}+").alias("mots"))
        .filter(pl.col("mots").is_between(8, 46))
        .group_by("id").agg(pl.all().sort_by("mots", descending=True).first())
        .sort("id")
        .collect(engine="streaming")
    )
    paires = []
    vus = set()
    for source, quota in [("assemblee", 8), ("senat", 7), ("uk_commons", 7), ("us_congress", 8)]:
        lignes = pool.filter(pl.col("source") == source).rows(named=True)
        rng.shuffle(lignes)
        for j in range(quota):
            candidats = [r for r in lignes if r["clean_text"] not in vus]
            marques = [r for r in candidats if r["clean_text"].rstrip().endswith(("!", "?"))]
            a = (marques if j % 2 == 0 and marques else candidats)[0]
            proches = [r for r in candidats if r["clean_text"] != a["clean_text"]
                       and abs(r["mots"] - a["mots"]) <= 4]
            if j % 2 == 0:
                sobres = [r for r in proches if r["clean_text"].rstrip().endswith(".")]
                proches = sobres or proches
            b = min(proches, key=lambda r: abs(r["nrc_A_mean"] - a["nrc_A_mean"]))
            vus.update((a["clean_text"], b["clean_text"]))
            if rng.randrange(2):
                a, b = b, a
            paires.append((a["id"], b["id"], a["clean_text"], b["clean_text"]))
    rng.shuffle(paires)
    with PAIRES.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id_a", "id_b", "A", "B"])
        writer.writerows(paires)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["preparer", "1", "2"])
    action = parser.parse_args().action
    if not PAIRES.exists():
        preparer()
    if action == "preparer":
        return
    sortie = DATA / f"arousal_reponses_{action}.csv"
    faits = set()
    if sortie.exists():
        with sortie.open(encoding="utf-8", newline="") as f:
            faits = {int(r["paire"]) for r in csv.DictReader(f)}
    print("Qui exprime le plus d'urgence, de tension ou d'enthousiasme ?")
    print("Juge la formulation du locuteur. Tiens compte des citations et des négations.")
    with PAIRES.open(encoding="utf-8", newline="") as f, sortie.open("a", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        if out.tell() == 0:
            writer.writerow(["paire", "decision"])
        for i, r in enumerate(csv.DictReader(f), 1):
            if i in faits:
                continue
            print(f"\n{i}/30\nA  {r['A']}\nB  {r['B']}")
            while True:
                choix = input("a / b / e = égal / i = incertain / q = quitter > ").strip().lower()
                if choix == "q":
                    return
                if choix in CHOIX:
                    break
            writer.writerow([i, CHOIX[choix]])
            out.flush()
    print("30 réponses enregistrées.")


if __name__ == "__main__":
    main()
