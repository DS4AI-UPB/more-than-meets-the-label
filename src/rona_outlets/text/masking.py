"""Remove known shortcuts from article texts before classification."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

from rona_outlets.text.normalize import strip_diacritics

AMBIGUOUS_NAMES = frozenset(
    {
        "adevarul",
        "comisarul",
        "context",
        "criterii",
        "curentul",
        "gandeste",
        "libertatea",
        "obiectiv",
        "secretele",
        "ziare",
    }
)
DOMAIN_ONLY_NAMES = frozenset({"news"})
OUTLET_TOKEN = " SITENAME "
ENTITY_TOKEN = "ENT"

_TLD = r"\.(?:ro|com|net|org|info)"
_NOT_SENTENCE_START = r"(?<![.!?:\n]\s)(?<!^)"
_CAPITALIZED = re.compile(r"(?<![.!?:\n]\s)(?<!^)\b(?!SITENAME\b)[A-ZĂÂÎȘȚŞŢ][\wăâîșțşţ]+", re.M)


def outlet_name(domain: str) -> str:
    parts = [p for p in str(domain).lower().split(".") if p]
    return parts[-2] if len(parts) >= 2 else (parts[0] if parts else "")


def _alternation(names: Iterable[str]) -> str:
    return "|".join(map(re.escape, names))


def mask_outlet_names(texts: pd.Series, domains: Iterable[str]) -> pd.Series:
    """Replace outlet names (Digi24, ActiveNews, hotnews.ro) with SITENAME."""
    names = sorted({n for n in map(outlet_name, domains) if len(n) >= 4}, key=len, reverse=True)
    if not names:
        return texts
    texts = texts.astype(object)
    out = texts.str.replace(
        re.compile(r"\b(?:[\w-]+\.)*(?:" + _alternation(names) + r")" + _TLD + r"\b", re.I), OUTLET_TOKEN, regex=True
    )
    distinct = [n for n in names if n not in AMBIGUOUS_NAMES and n not in DOMAIN_ONLY_NAMES]
    if distinct:
        out = out.str.replace(re.compile(r"\b(?:" + _alternation(distinct) + r")\b", re.I), OUTLET_TOKEN, regex=True)
    common = [n.capitalize() for n in names if n in AMBIGUOUS_NAMES]
    if common:
        out = out.str.replace(
            re.compile(_NOT_SENTENCE_START + r"\b(?:" + _alternation(common) + r")\b", re.M), OUTLET_TOKEN, regex=True
        )
    return out


def mask_capitalized(text: str) -> str:
    return _CAPITALIZED.sub(ENTITY_TOKEN, text)


def _fold(s: str) -> str:
    return strip_diacritics(s).lower()


def find_outlet_names(
    titles: pd.Series, outlets: Sequence[str], aliases: Mapping[str, Sequence[str]] | None = None
) -> pd.Series:
    aliases = aliases or {}
    patterns = []
    for o in outlets:
        names = {_fold(o), _fold(outlet_name(o))} | {_fold(a) for a in aliases.get(o, ())}
        names = {n for n in names if len(n) >= 3}
        alt = _alternation(sorted(names, key=len, reverse=True))
        patterns.append((o, re.compile(r"[\-|–—:]\s*(?:" + alt + r")\s*$")))
    folded = titles.fillna("").map(_fold).str.strip()
    return folded.map(lambda t: ";".join(o for o, p in patterns if p.search(t)))


_TITLE_SITE = re.compile(r"\s*(?:[-–—|:/•]\s*)?SITENAME\s*(?:[-–—|:/•]\s*)?")


def strip_outlet_from_titles(titles: pd.Series, domains: Iterable[str]) -> pd.Series:
    masked = mask_outlet_names(titles, domains)
    ends = masked.str.replace(re.compile(r"(?:\s*[-–—|:/•]\s*SITENAME\s*)+$"), "", regex=True)
    ends = ends.str.replace(re.compile(r"^\s*SITENAME\s*[-–—|:/•]\s*"), "", regex=True)
    inner = ends.str.replace(_TITLE_SITE, " publicația ", regex=True)
    inner = inner.str.replace(r"\s+", " ", regex=True).str.replace(r"\s+([,.;:!?])", r"\1", regex=True)
    return inner.str.strip()
