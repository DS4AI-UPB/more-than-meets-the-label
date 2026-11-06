"""Romanian text normalization and tokenization shared by the classifier, the style features and the vocabulary."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

TOKEN_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)

_CEDILLA = str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț"})


def normalize_cedilla(text: str) -> str:
    return text.translate(_CEDILLA)


def normalize_romanian(texts: pd.Series) -> pd.Series:
    return texts.str.replace("ş", "ș").str.replace("ţ", "ț").str.replace("Ş", "Ș").str.replace("Ţ", "Ț")


def python_strings(texts: pd.Series) -> pd.Series:
    return texts.astype(object)


def strip_diacritics(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def target_key(text: str) -> str:
    folded = strip_diacritics(normalize_cedilla(str(text))).lower()
    return " ".join(re.sub(r"[^\w]+|_", " ", folded).split())
