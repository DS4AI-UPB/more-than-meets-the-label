"""Text rules of the cleaning: normalization, language, promotional lines and boilerplate keys."""

from __future__ import annotations

import hashlib
import re

from rona_outlets.text.normalize import strip_diacritics
from rona_outlets.utils.hashing import stable_hash

ROMANIAN_MARKERS = frozenset(
    {
        "aceasta",
        "acest",
        "acesta",
        "acestea",
        "acum",
        "aici",
        "altfel",
        "anul",
        "are",
        "asa",
        "astfel",
        "avea",
        "cand",
        "catre",
        "cea",
        "cel",
        "conform",
        "cu",
        "cum",
        "daca",
        "decat",
        "declarat",
        "deja",
        "despre",
        "din",
        "dintre",
        "doar",
        "doua",
        "dupa",
        "este",
        "face",
        "fi",
        "fiecare",
        "fiind",
        "foarte",
        "fost",
        "iar",
        "inca",
        "isi",
        "lor",
        "lui",
        "mai",
        "nu",
        "pe",
        "pentru",
        "poate",
        "potrivit",
        "prin",
        "romania",
        "romaniei",
        "sau",
        "spus",
        "sunt",
        "toate",
        "totul",
        "trebuie",
        "unde",
        "unei",
        "unui",
        "vom",
        "vor",
    }
)
MIN_ROMANIAN_SHARE = 0.03

_PROMO_RE = re.compile(
    r"^(citeste si|cititi si|citeste mai mult|citeste articolul|vezi si|vezi aici|vezi video|"
    r"vezi galeria|urmareste|urmariti|aboneaza|abonati|share this|distribuie|recomandarea|"
    r"te ar putea interesa|stiri pe google|sursa foto|foto |video |galerie foto)"
)
_CAPTION_RE = re.compile(r"\b(foto|photo|sursa foto|captura)\s*:")
_DATE_ONLY_RE = re.compile(r"^[\d\s./:,-]+$")
SHORT_PARAGRAPH_WORDS = 25
BOILERPLATE_MAX_WORDS = 60
SENTENCE_MIN_WORDS = 6


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", strip_diacritics(text).lower()).strip()


def romanian_share(text: str) -> float:
    tokens = re.findall(r"[a-z]+", normalize_text(text[:20000]))
    return sum(t in ROMANIAN_MARKERS for t in tokens) / len(tokens) if tokens else 0.0


def is_romanian(text: str) -> bool:
    return romanian_share(text) >= MIN_ROMANIAN_SHARE


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n") if p.strip()]


def _norm(paragraph: str) -> str:
    return " ".join(re.sub(r"[^a-z]+", " ", normalize_text(paragraph)).split())


def _key(tag: str, text: str) -> int:
    return stable_hash(f"{tag}:{text}")


def paragraph_keys(paragraph: str) -> list[int]:
    words = _norm(paragraph).split()
    if not words or len(words) > BOILERPLATE_MAX_WORDS:
        return []
    keys = [_key("F", " ".join(words))]
    if 4 < len(words) <= SHORT_PARAGRAPH_WORDS:
        keys.append(_key("P", " ".join(words[:4])))
    return keys


def split_sentences(paragraph: str) -> list[str]:
    """The sentences of one paragraph, with the splitter that defines the passages' sentence ranges."""
    from rona_outlets.corpus.sentences import split_sentences as _split

    return [s.text for s in _split(paragraph.replace("\n", " "))]


def sentence_key(sentence: str) -> int | None:
    """Key of a sentence for sentence-level boilerplate (None for sentences too short to be boilerplate)."""
    words = _norm(sentence).split()
    return _key("S", " ".join(words)) if len(words) >= SENTENCE_MIN_WORDS else None


def sentence_keys(paragraph: str) -> set[int]:
    return {k for k in map(sentence_key, split_sentences(paragraph)) if k is not None}


def is_promo_or_caption(paragraph: str) -> bool:
    norm = normalize_text(paragraph)
    if len(norm.split()) > SHORT_PARAGRAPH_WORDS:
        return False
    return bool(_PROMO_RE.match(_norm(paragraph)) or _CAPTION_RE.search(norm) or _DATE_ONLY_RE.match(norm))


def is_title_repeat(paragraph: str, title: str) -> bool:
    p, t = _norm(paragraph), _norm(title)
    if not p or not t:
        return False
    return p == t or (len(p) >= 20 and (t.startswith(p) or p.startswith(t)))


def text_hash(text: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", " ", text.lower()).strip().encode("utf-8")).hexdigest()[:16]
