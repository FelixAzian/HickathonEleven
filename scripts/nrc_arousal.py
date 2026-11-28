"""Calcule les scores NRC d'arousal par phrase pour un discours en anglais."""

import csv
import re
from collections.abc import Iterator, Mapping
from io import TextIOWrapper
from pathlib import Path
from typing import TypedDict
from zipfile import ZipFile


_LEXICON_ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "NRC-VAD-Lexicon-v2.1.zip"
_LEXICON_MEMBER = "NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt"
_CHUNK = re.compile(r"[^.!?\n]+[.!?]*")
_BOUNDARY_WITH_ABBREVIATIONS = re.compile(
    r"(?i:\b(?:h\.[ \t]*(?:r|res)|s(?:\.[ \t]*res)?)\.(?=[ \t]*\d))"
    r"|(?i:\b(?:mr|mrs|ms|dr|prof|hon|rt|rep|sen|gov)\.)(?=[ \t]+[^\W\d_])"
    r"|(?<=\d)\.(?=\d)"
    r"|(?P<boundary>[.!?\n]+)"
)
_WORD = re.compile(r"[^\W\d_]+")
_TOKEN = re.compile(r"[^\W\d_]+|[^\s]")


class ArousalChunk(TypedDict):
    chunk_index: int
    text: str
    word_count: int
    nrc_hit_count: int
    arousal_mean: float
    high_arousal_fraction: float


def load_arousal_lexicon(path: str | Path = _LEXICON_ARCHIVE) -> dict[str, float]:
    """Charge le lexique anglais NRC VAD v2.1 et ramène l'arousal sur [0, 1]."""
    with ZipFile(path) as archive, archive.open(_LEXICON_MEMBER) as file:
        rows = csv.DictReader(TextIOWrapper(file, encoding="utf-8-sig"), delimiter="\t")
        return {
            " ".join(row["term"].casefold().split()): (float(row["arousal"]) + 1.0) / 2.0
            for row in rows
        }


def _matched_terms(
    tokens: list[str], lexicon: Mapping[str, float]
) -> Iterator[tuple[int, int, float]]:
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if index + 1 < len(tokens):
            phrase_score = lexicon.get(f"{token} {tokens[index + 1]}")
            if phrase_score is not None:
                # Une expression reconnue donne son score à chacun de ses deux tokens.
                yield index, 2, phrase_score
                index += 2
                continue

        if _WORD.fullmatch(token):
            word_score = lexicon.get(token)
            if word_score is not None:
                yield index, 1, word_score
        index += 1


def weighted_arousal(
    text: str, lexicon: Mapping[str, float], baseline: float, modifiers: Mapping[str, float]
) -> float:
    """Moyenne des notes contextuelles des phrases, pondérée par leur nombre de mots."""
    total_score = 0.0
    total_words = 0
    for chunk in _split_chunks(text, protect_abbreviations=False):
        words = len(_WORD.findall(chunk))
        if words == 0:
            continue
        tokens = _TOKEN.findall(chunk.casefold())
        scores = []
        polar_scores = []
        for index, size, raw in _matched_terms(tokens, lexicon):
            factor = modifiers.get(tokens[index - 1], 1.0) if index else 1.0
            adjusted = min(1.0, max(0.0, 0.5 + (raw - 0.5) * factor))
            scores.extend([adjusted] * size)
            if raw < 0.4 or raw > 0.6:
                polar_scores.extend([adjusted] * size)
        selected = polar_scores or scores
        score = sum(selected) / len(selected) if selected else baseline
        total_score += words * score
        total_words += words
    return total_score / total_words if total_words else baseline


def _split_chunks(text: str, protect_abbreviations: bool) -> list[str]:
    if not protect_abbreviations:
        return _CHUNK.findall(text)

    chunks = []
    start = 0
    for match in _BOUNDARY_WITH_ABBREVIATIONS.finditer(text):
        if match.lastgroup == "boundary":
            chunks.append(text[start:match.end()])
            start = match.end()
    chunks.append(text[start:])
    return chunks


def score_arousal_chunks(
    text: str | None, lexicon: Mapping[str, float], *, protect_abbreviations: bool = False
) -> list[ArousalChunk]:
    """Renvoie les scores par phrase, en conservant la ponctuation finale."""
    chunks = [
        chunk.strip() for chunk in _split_chunks(text or "", protect_abbreviations)
        if _WORD.search(chunk)
    ]
    results: list[ArousalChunk] = []
    for index, chunk in enumerate(chunks or [""], start=1):
        tokens = _TOKEN.findall(chunk.casefold())
        scores = []
        for _, size, score in _matched_terms(tokens, lexicon):
            scores.extend([score] * size)
        hits = len(scores)
        results.append({
            "chunk_index": index,
            "text": chunk,
            "word_count": len(_WORD.findall(chunk)),
            "nrc_hit_count": hits,
            "arousal_mean": sum(scores) / hits if hits else 0.5,
            "high_arousal_fraction": sum(score > 0.6 for score in scores) / hits if hits else 0.0,
        })
    return results
