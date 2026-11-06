"""Cleaning: the scraper's raw article files -> the corpus."""

from __future__ import annotations

import csv
import logging
import os
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from rona_outlets.config import CleaningSettings
from rona_outlets.corpus import raw as R
from rona_outlets.corpus.textrules import (
    is_promo_or_caption,
    is_romanian,
    is_title_repeat,
    paragraph_keys,
    split_paragraphs,
    text_hash,
)
from rona_outlets.utils.hashing import quick_fingerprint
from rona_outlets.utils.io import atomic_write_json, iter_csv, read_json
from rona_outlets.utils.provenance import stamp

log = logging.getLogger("rona_outlets")

ARTICLE_COLUMNS = (
    "article_id",
    "outlet",
    "title",
    "text",
    "word_count",
    "published_date",
    "date_source",
    "group",
    "author",
    "fetch_method",
    "text_hash",
)
_RAW_FOR = {
    "article_id": "URL",
    "outlet": "Domain",
    "title": "Title",
    "published_date": "Published Date",
    "date_source": "Date Source",
    "author": "Author",
    "fetch_method": "Fetch Method",
}


def iter_raw(files: list[Path], stats: dict[str, Counter] | None = None) -> Iterator[dict[str, str]]:
    """Rows of all raw files, skipping rows without text and URLs already seen."""
    seen: set[str] = set()
    n = 0
    for path in files:
        for row in iter_csv(path):
            n += 1
            if n % 100_000 == 0:
                log.info("  %d rows", n)
            outlet = row.get("Domain", "").strip().lower()
            if stats is not None:
                stats[outlet]["input"] += 1
            if not (row.get("Text") or "").strip():
                if stats is not None:
                    stats[outlet]["dropped_no_text"] += 1
                continue
            if row["URL"] in seen:
                if stats is not None:
                    stats[outlet]["dropped_duplicate_url"] += 1
                continue
            seen.add(row["URL"])
            yield row


def count_paragraphs(files: list[Path]) -> tuple[Counter, dict[str, Counter]]:
    docs: Counter = Counter()
    counts: dict[str, Counter] = defaultdict(Counter)
    for row in iter_raw(files):
        if not is_romanian(row["Text"]):
            continue
        docs[row["Domain"]] += 1
        keys: set[int] = set()
        for paragraph in split_paragraphs(row["Text"]):
            keys.update(paragraph_keys(paragraph))
        counts[row["Domain"]].update(keys)
    return docs, counts


def boilerplate_keys(docs: Counter, counts: dict[str, Counter], min_share: float, min_docs: int) -> dict[str, set]:
    return {d: {k for k, n in c.items() if n >= max(min_docs, min_share * docs[d])} for d, c in counts.items()}


def pass1(files: list[Path], work: Path, s: CleaningSettings) -> tuple[dict[str, set], dict[str, Counter]]:
    """Pass 1, saved in the work folder and reused while the raw files and the settings are unchanged."""
    cp = work / "pass1.json"
    fp = quick_fingerprint(files, {"min_share": s.min_share, "min_docs": s.min_docs, "format": 1})
    saved = read_json(cp)
    if saved and saved.get("fingerprint") == fp:
        log.info("cleaning pass 1/3: reusing %s (raw files and settings unchanged)", cp)
        counts = defaultdict(
            Counter, {d: Counter({int(k): n for k, n in kv.items()}) for d, kv in saved["counts"].items()}
        )
        return {d: set(c) for d, c in counts.items()}, counts
    log.info("cleaning pass 1/3: repeated paragraphs per outlet")
    docs, all_counts = count_paragraphs(files)
    boiler = boilerplate_keys(docs, all_counts, s.min_share, s.min_docs)
    counts = defaultdict(Counter, {d: Counter({k: all_counts[d][k] for k in keys}) for d, keys in boiler.items()})
    atomic_write_json(
        cp,
        {
            "fingerprint": fp,
            "raw_files": [f.name for f in files],
            "counts": {d: {str(k): n for k, n in c.items()} for d, c in counts.items()},
        },
    )
    return boiler, counts


def clean_text(text: str, title: str, boilerplate: set[int]) -> tuple[str, list[str]]:
    kept, removed = [], []
    for i, paragraph in enumerate(split_paragraphs(text)):
        if (
            not kept
            and i < 3
            and is_title_repeat(paragraph, title)
            or is_promo_or_caption(paragraph)
            or any(k in boilerplate for k in paragraph_keys(paragraph))
        ):
            removed.append(paragraph)
        else:
            kept.append(paragraph)
    return "\n".join(kept), removed


def _article_row(row: dict[str, str], text: str) -> list[str]:
    out = {c: row.get(src, "") for c, src in _RAW_FOR.items()}
    out.update(
        outlet=row.get("Domain", "").strip().lower(),
        text=text,
        word_count=str(len(text.split())),
        group=R.group_of_label(row.get("Label", "")),
        text_hash=text_hash(text),
    )
    return [out[c] for c in ARTICLE_COLUMNS]


class _CsvAppender:
    def __init__(self, path: Path, header: tuple[str, ...]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(header)

    def write(self, row: list[str]) -> None:
        self.w.writerow(row)

    def close(self) -> None:
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()


def clean(
    raw_dir: str | Path,
    output: str | Path,
    work: str | Path,
    settings: CleaningSettings | None = None,
    registry_outlets: set[str] | None = None,
) -> dict[str, Counter]:
    """Clean every article file of `raw_dir` into `output` (data/articles.csv)."""
    s = settings or CleaningSettings()
    raw_dir, output, work = Path(raw_dir), Path(output), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    files = R.article_files(raw_dir)
    log.info("raw files: %s", ", ".join(f.name for f in files))
    boiler, counts = pass1(files, work, s)
    examples: dict[str, dict[int, str]] = defaultdict(dict)
    stats: dict[str, Counter] = defaultdict(Counter)
    labels_by_hash: dict[str, set[str]] = defaultdict(set)

    log.info("cleaning pass 2/3: cleaning articles")
    temp = work / "pass2.tmp.csv"
    out2 = _CsvAppender(temp, ARTICLE_COLUMNS)
    for row in iter_raw(files, stats):
        domain, outlet = row["Domain"], row["Domain"].strip().lower()
        if not is_romanian(row["Text"]):
            stats[outlet]["dropped_not_romanian"] += 1
            continue
        site_bp = boiler.get(domain, set())
        text, removed = clean_text(row["Text"], row.get("Title", ""), site_bp)
        stats[outlet]["paragraphs_removed"] += len(removed)
        for paragraph in removed:
            for key in paragraph_keys(paragraph):
                if key in site_bp:
                    examples[domain].setdefault(key, paragraph)
        if len(text.split()) < s.min_words:
            stats[outlet]["dropped_too_short_after_cleaning"] += 1
            continue
        labels_by_hash[text_hash(text)].add(row["Label"])
        out2.write(_article_row(row, text))
    out2.close()

    log.info("cleaning pass 3/3: copies, cross-label texts, outlets outside the registry")
    final = output.with_name(output.name + ".tmp")
    out3 = _CsvAppender(final, ARTICLE_COLUMNS)
    emitted: set[str] = set()
    for row in iter_csv(temp):
        outlet, h = row["outlet"], row["text_hash"]
        if len(labels_by_hash[h]) > 1:
            stats[outlet]["dropped_label_conflict"] += 1
            continue
        if not s.keep_duplicates and h in emitted:
            stats[outlet]["dropped_duplicate_text"] += 1
            continue
        emitted.add(h)
        if registry_outlets is not None and outlet not in registry_outlets:
            stats[outlet]["dropped_not_in_registry"] += 1
            continue
        stats[outlet]["kept"] += 1
        out3.write([row[c] for c in ARTICLE_COLUMNS])
    out3.close()
    temp.unlink()
    output.parent.mkdir(parents=True, exist_ok=True)
    os.replace(final, output)

    raw_info = [f.describe(digest=True) for f in R.scan(raw_dir)]
    write_reports(work, stats, counts, boiler, examples, s, raw_info, output)
    return stats


def per_outlet_table(stats: dict[str, Counter]) -> pd.DataFrame:
    df = pd.DataFrame([{"outlet": outlet, **c} for outlet, c in stats.items()]).fillna(0)
    if not len(df):
        return df
    cols = (
        ["outlet", "input", "kept"] + sorted(c for c in df.columns if c.startswith("dropped_")) + ["paragraphs_removed"]
    )
    for c in cols:
        if c not in df.columns:
            df[c] = 0
    df[cols[1:]] = df[cols[1:]].astype(int)
    return df[cols].sort_values("input", ascending=False).reset_index(drop=True)


def write_reports(
    work: Path,
    stats: dict[str, Counter],
    counts: dict[str, Counter],
    boilerplate: dict[str, set],
    examples: dict[str, dict[int, str]],
    settings: CleaningSettings,
    raw_info: list[dict],
    output: Path,
) -> None:
    table = per_outlet_table(stats)
    table.to_csv(work / "per_outlet.csv", index=False)
    rows = []
    for domain, keys in boilerplate.items():
        for key in sorted(keys, key=lambda k: -counts[domain][k]):
            if key in examples[domain]:
                rows.append(
                    {
                        "outlet": domain.strip().lower(),
                        "articles": counts[domain][key],
                        "paragraph": examples[domain][key],
                    }
                )
    bp = pd.DataFrame(rows, columns=["outlet", "articles", "paragraph"]).drop_duplicates(["outlet", "paragraph"])
    bp.to_csv(work / "boilerplate.csv", index=False)

    lines = []
    for _, r in table.iterrows():
        dropped = {c.removeprefix("dropped_"): int(r[c]) for c in table.columns if c.startswith("dropped_") and r[c]}
        lines.append(
            f"{r['outlet']:28s} kept {r['kept']:>7} of {r['input']:>7} | paragraphs removed "
            f"{r['paragraphs_removed']:>7} | "
            + (", ".join(f"{k}={v}" for k, v in dropped.items()) or "nothing dropped")
        )
        for domain in (d for d in boilerplate if d.strip().lower() == r["outlet"]):
            shown: set[str] = set()
            for key in sorted(boilerplate[domain], key=lambda k: -counts[domain][k]):
                if key in examples[domain] and examples[domain][key] not in shown and len(shown) < 3:
                    shown.add(examples[domain][key])
                    lines.append(f"{'':30s}boilerplate x{counts[domain][key]}: {examples[domain][key][:110]!r}")
    totals = table.drop(columns="outlet").sum() if len(table) else pd.Series(dtype=int)
    dropped = {
        c.removeprefix("dropped_"): int(totals[c]) for c in totals.index if c.startswith("dropped_") and totals[c]
    }
    lines += [
        "-" * 100,
        f"TOTAL kept {int(totals.get('kept', 0))} of {int(totals.get('input', 0))} | "
        + ", ".join(f"{k}={v}" for k, v in dropped.items()),
    ]
    (work / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_write_json(
        work / "cleaning.json",
        {
            **stamp(),
            "output": str(output),
            "raw_files": raw_info,
            "settings": asdict(settings),
            "totals": {k: int(v) for k, v in totals.items()},
        },
    )
    for line in lines[-2:]:
        log.info(line)
