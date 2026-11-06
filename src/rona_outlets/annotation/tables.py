"""The model outputs -> the tidy input tables of the analyses."""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path

import pandas as pd

from rona_outlets.annotation.scope import RunFolder
from rona_outlets.config import Settings

log = logging.getLogger("rona_outlets")

PASSAGE_COLUMNS = (
    "passage_id",
    "article_id",
    "outlet",
    "group",
    "selection",
    "suggested_categories",
    "has_evaluation",
    "sentence_start",
    "sentence_end",
    "word_count",
    "repaired",
    "extraction_status",
)
MENTION_COLUMNS = (
    "passage_id",
    "article_id",
    "outlet",
    "group",
    "selection",
    "category",
    "polarity",
    "target",
    "opinion",
    "new_category",
)
RELATION_COLUMNS = (
    "passage_id",
    "article_id",
    "outlet",
    "group",
    "selection",
    "relation_type",
    "head",
    "tail",
    "phrase",
)
ANNOTATED_COLUMNS = ("article_id", "outlet", "group", "passages", "controls", "mentions", "windows", "truncated")


class _Table:
    def __init__(self, path: Path, columns: tuple[str, ...]):
        self.path, self.columns = path, columns
        self.tmp = path.with_name(path.name + ".tmp")
        self.f = open(self.tmp, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(columns)
        self.rows = 0

    def write(self, row: dict) -> None:
        self.w.writerow([row.get(c, "") for c in self.columns])
        self.rows += 1

    def close(self, commit: bool = True) -> None:
        self.f.close()
        if commit:
            os.replace(self.tmp, self.path)
        else:
            self.tmp.unlink(missing_ok=True)


def _corpus_ids(articles_csv: Path) -> set[str] | None:
    if not articles_csv.exists():
        return None
    return set(pd.read_csv(articles_csv, usecols=["article_id"], dtype=str, keep_default_na=False)["article_id"])


def build(settings: Settings, out_dir: str | Path | None = None) -> dict[str, int]:
    folder = RunFolder.of(settings)
    source = settings.annotation.source
    out = Path(out_dir or settings.path("data"))
    out.mkdir(parents=True, exist_ok=True)
    scope = folder.scope().set_index("article_id")
    group_of = scope["group"].to_dict()
    in_corpus = _corpus_ids(Path(settings.path("data")) / "articles.csv")
    tables = {
        "mentions": _Table(out / f"mentions_{source}.csv", MENTION_COLUMNS),
        "relations": _Table(out / f"relations_{source}.csv", RELATION_COLUMNS),
        "annotated": _Table(out / f"annotated_{source}.csv", ANNOTATED_COLUMNS),
    }
    if not settings.annotation.passages_from:
        tables["passages"] = _Table(out / "passages.csv", PASSAGE_COLUMNS)
        tables["passage_texts"] = _Table(out / "passage_texts.csv", ("passage_id", "text"))
    left_out = 0
    try:
        for rec in folder.records():
            aid = rec["article_id"]
            if aid not in group_of:
                continue
            if in_corpus is not None and aid not in in_corpus:
                left_out += 1
                continue
            base = {"article_id": aid, "outlet": rec.get("outlet", ""), "group": group_of[aid]}
            n_mentions = 0
            for p in rec["passages"]:
                pb = {**base, "passage_id": p["passage_id"], "selection": p.get("selection", "llm")}
                if "passages" in tables:
                    tables["passages"].write(
                        {
                            **pb,
                            "suggested_categories": ";".join(p.get("categories", [])),
                            "has_evaluation": int(bool(p.get("has_evaluation"))),
                            "sentence_start": p["sentence_start"],
                            "sentence_end": p["sentence_end"],
                            "word_count": p["word_count"],
                            "repaired": int(bool(p.get("repaired"))),
                            "extraction_status": p.get("extraction", {}).get("status", ""),
                        }
                    )
                    tables["passage_texts"].write({"passage_id": p["passage_id"], "text": p["text"]})
                for a in p.get("aspects", []):
                    n_mentions += pb["selection"] == "llm"
                    tables["mentions"].write(
                        {
                            **pb,
                            "category": a["category"],
                            "polarity": a["polarity"],
                            "target": a["aspect_term"],
                            "opinion": a["opinion_term"],
                            "new_category": a.get("new_category", ""),
                        }
                    )
                for r in p.get("relations", []):
                    tables["relations"].write(
                        {
                            **pb,
                            "relation_type": r["relation"],
                            "head": r["head"],
                            "tail": r["tail"],
                            "phrase": r["phrase"],
                        }
                    )
            tables["annotated"].write(
                {
                    **base,
                    "passages": sum(p.get("selection", "llm") == "llm" for p in rec["passages"]),
                    "controls": sum(p.get("selection") == "random" for p in rec["passages"]),
                    "mentions": n_mentions,
                    "windows": rec.get("selection", {}).get("windows", 0),
                    "truncated": rec.get("usage", {}).get("truncated", 0),
                }
            )
    except BaseException:
        for t in tables.values():
            t.close(commit=False)
        raise
    for t in tables.values():
        t.close()
    counts = {t.path.name: t.rows for t in tables.values()}
    if left_out:
        log.info("%d annotated articles left out: no longer in %s", left_out, "articles.csv")
    for name, n in counts.items():
        log.info("%-32s %d rows", name, n)
    return counts
