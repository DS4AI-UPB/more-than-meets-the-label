"""The input data contract: which tables the analyses read, and which columns each must have."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TableSchema:
    name: str
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()
    description: str = ""
    per_source: bool = False

    def filename(self, source: str | None = None) -> str:
        return f"{self.name}_{source}.csv" if self.per_source else f"{self.name}.csv"


ARTICLES = TableSchema(
    "articles",
    ("article_id", "outlet", "title", "text", "word_count"),
    ("published_date", "date_source", "group", "author", "fetch_method", "text_hash"),
    "The cleaned corpus, one row per article (RQ1, style, vocabulary, Table 1).",
)
PASSAGES = TableSchema(
    "passages",
    ("passage_id", "article_id", "outlet"),
    (
        "suggested_categories",
        "group",
        "selection",
        "has_evaluation",
        "sentence_start",
        "sentence_end",
        "word_count",
        "repaired",
        "extraction_status",
        "text",
    ),
    "Every selected passage, including passages without mentions; suggested_categories = the categories proposed "
    "at passage selection, ';'-separated (used by the 'fallback_to_suggested' specifications).",
)
PASSAGE_TEXTS = TableSchema(
    "passage_texts",
    ("passage_id", "text"),
    (),
    "The text of every passage (only the hand-validation sheet reads it).",
)
MENTIONS = TableSchema(
    "mentions",
    ("passage_id", "article_id", "outlet", "category", "polarity"),
    ("target", "group", "selection", "opinion", "new_category", "category_model", "category_rule"),
    "Target mentions proposed by one measuring model: category of public life and polarity "
    "(positive / neutral / negative).",
    per_source=True,
)
RELATIONS = TableSchema(
    "relations",
    ("passage_id", "article_id", "outlet", "relation_type"),
    ("group", "selection", "head", "tail", "phrase"),
    "Source-target relations with their type.",
    per_source=True,
)
ANNOTATED = TableSchema(
    "annotated",
    ("article_id", "outlet", "passages", "mentions"),
    ("group", "controls", "windows", "truncated"),
    "Every article the model read, with its number of passages and mentions (Table 1, coverage).",
    per_source=True,
)
SPLITS = TableSchema(
    "splits", ("outlet", "split"), (), "The released outlet-disjoint split: outlet -> train / dev / test."
)

ALL = (
    ARTICLES,
    PASSAGES,
    PASSAGE_TEXTS,
    MENTIONS,
    RELATIONS,
    ANNOTATED,
    SPLITS,
)

SELECTED, RANDOM = "llm", "random"

POLARITIES = ("positive", "neutral", "negative")
SPLIT_NAMES = ("train", "dev", "test")


def articles_path(settings) -> Path:
    return Path(settings.path("data")) / ARTICLES.filename()
