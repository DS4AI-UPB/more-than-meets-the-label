"""Romanian-aware sentence splitting that keeps paragraph boundaries and global indices."""

from __future__ import annotations

import re
from dataclasses import dataclass

ABBREVIATIONS = frozenset(
    {
        "dl",
        "dna",
        "dnei",
        "dlui",
        "d",
        "prof",
        "conf",
        "lect",
        "dr",
        "ing",
        "ec",
        "av",
        "gen",
        "col",
        "lt",
        "cpt",
        "mr",
        "sf",
        "st",
        "pr",
        "art",
        "alin",
        "lit",
        "nr",
        "pag",
        "pp",
        "p",
        "pct",
        "cap",
        "vol",
        "ed",
        "etc",
        "str",
        "bd",
        "bdul",
        "sos",
        "jud",
        "mun",
        "com",
        "loc",
        "sect",
        "mil",
        "mld",
        "mii",
        "sec",
        "min",
        "max",
        "aprox",
        "resp",
        "tel",
        "fig",
        "ex",
        "vs",
        "cf",
        "ian",
        "feb",
        "mar",
        "apr",
        "iun",
        "iul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "ș.a",
        "ş.a",
        "s.a",
        "ș.a.m.d",
        "ş.a.m.d",
        "a.c",
        "î.hr",
        "d.hr",
        "s.r.l",
        "s.a.r.l",
        "inc",
        "ltd",
        "co",
    }
)
_END_RE = re.compile(r"[.!?…]+[\"”»’)\]]*")
_NEXT_START_RE = re.compile(r"\s+(?=[\"„“«(\[]?[A-ZĂÂÎȘŞȚŢ0-9])")
MAX_SENTENCE_WORDS = 120


@dataclass(frozen=True)
class Sentence:
    idx: int
    text: str
    paragraph: int
    words: int


def _is_abbreviation(chunk: str) -> bool:
    words = chunk.rstrip(".").split()
    if not words:
        return False
    token = words[-1].lstrip('"„“«([').lower()
    return token in ABBREVIATIONS or (len(token) == 1 and token.isalpha())


def _split_paragraph(paragraph: str) -> list[str]:
    parts, start = [], 0
    for end_match in _END_RE.finditer(paragraph):
        end = end_match.end()
        nxt = _NEXT_START_RE.match(paragraph, end)
        if not nxt:
            continue
        candidate = paragraph[start:end]
        if paragraph[end_match.start()] == "." and _is_abbreviation(candidate):
            continue
        parts.append(candidate.strip())
        start = nxt.end()
    tail = paragraph[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_long(sentence: str) -> list[str]:
    words = sentence.split()
    if len(words) <= MAX_SENTENCE_WORDS:
        return [sentence]
    pieces = [p.strip() for p in re.split(r"(?<=[;:])\s+", sentence) if p.strip()]
    out = []
    for piece in pieces:
        pw = piece.split()
        for i in range(0, len(pw), MAX_SENTENCE_WORDS):
            out.append(" ".join(pw[i : i + MAX_SENTENCE_WORDS]))
    return out


def split_sentences(text: str) -> list[Sentence]:
    sentences: list[Sentence] = []
    for p_idx, paragraph in enumerate(p for p in text.split("\n") if p.strip()):
        for raw in _split_paragraph(" ".join(paragraph.split())):
            for piece in _split_long(raw):
                sentences.append(Sentence(len(sentences), piece, p_idx, len(piece.split())))
    return sentences
