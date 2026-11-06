"""Step 1: select short, self-contained passages (<= 300 words) of an article."""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from rona_outlets.annotation.prompts import category_lines, parse_model_json
from rona_outlets.corpus.sentences import Sentence, split_sentences
from rona_outlets.corpus.textrules import normalize_text

SCHEMA_NAME = "passages"


@dataclass
class Passage:
    start: int
    end: int
    text: str
    word_count: int
    evidence: str = ""
    targets: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    has_evaluation: bool = True
    reason: str = ""
    selection: str = "llm"
    repaired: bool = False


def passage_id(article_id: str, start: int, end: int) -> str:
    return hashlib.sha1(f"{article_id}#{start}-{end}".encode()).hexdigest()[:12]


def response_schema(category_ids: list[str], max_passages: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "passages": {
                "type": "array",
                "maxItems": max_passages,
                "items": {
                    "type": "object",
                    "properties": {
                        "evidence": {"type": "string"},
                        "start": {"type": "integer"},
                        "end": {"type": "integer"},
                        "targets": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                        "categories": {
                            "type": "array",
                            "items": {"type": "string", "enum": list(category_ids)},
                            "maxItems": 3,
                        },
                        "has_evaluation": {"type": "boolean"},
                        "reason": {"type": "string"},
                    },
                    "required": ["evidence", "start", "end", "targets", "categories", "has_evaluation", "reason"],
                },
            }
        },
        "required": ["passages"],
    }


def windows(sentences: list[Sentence], max_words: int = 1200, overlap: int = 3) -> list[list[Sentence]]:
    out, i = [], 0
    while i < len(sentences):
        window, words = [], 0
        j = i
        while j < len(sentences) and (not window or words + sentences[j].words <= max_words):
            window.append(sentences[j])
            words += sentences[j].words
            j += 1
        out.append(window)
        if j >= len(sentences):
            break
        i = max(j - overlap, i + 1)
    return out


def build_prompt(
    template: str,
    window: list[Sentence],
    title: str,
    taxonomy: dict[str, Any],
    max_passages: int,
    max_words: int,
    min_words: int,
) -> str:
    numbered = "\n".join(f"[{s.idx}] {s.text}" for s in window)
    return template.format(
        max_passages=max_passages,
        max_words=max_words,
        min_words=min_words,
        taxonomy=category_lines(taxonomy),
        title=title.strip() or "(none)",
        sentences=numbered,
    )


def parse_response(raw: str) -> list[dict[str, Any]]:
    data = parse_model_json(raw)
    items = data.get("passages", []) if isinstance(data, dict) else []
    return [i for i in items if isinstance(i, dict)]


def normalize(text: str) -> str:
    text = normalize_text(text)
    return " ".join(re.sub(r"[^\w]+|_", " ", text).split())


def find_evidence(evidence: str, sentences: list[Sentence], lo: int, hi: int) -> int | None:
    """Index of the sentence in [lo, hi] that contains the evidence (exact, then fuzzy)."""
    parts = [normalize(p) for p in re.split(r"\.\.\.|…|\[\.\.\.\]", evidence)]
    parts = [p for p in parts if len(p) >= 8]
    if not parts:
        return None
    ev = max(parts, key=len)
    candidates = [s for s in sentences if lo <= s.idx <= hi]
    for s in candidates:
        if ev in normalize(s.text):
            return s.idx
    for a, b in zip(candidates, candidates[1:]):
        if ev in normalize(a.text + " " + b.text):
            return a.idx
    best, best_idx = 0.0, None
    for s in candidates:
        norm = normalize(s.text)
        m = SequenceMatcher(None, ev, norm, autojunk=False).find_longest_match(0, len(ev), 0, len(norm))
        ratio = m.size / len(ev)
        if ratio > best:
            best, best_idx = ratio, s.idx
    return best_idx if best >= 0.8 else None


def _words(sentences: list[Sentence], start: int, end: int) -> int:
    return sum(s.words for s in sentences[start : end + 1])


def fit_range(
    sentences: list[Sentence], start: int, end: int, anchor: int, max_words: int, min_words: int
) -> tuple[int, int] | None:
    """Shrink to max_words keeping `anchor`, then grow to min_words (preceding context first)."""
    if sentences[anchor].words > max_words:
        return None
    start, end = min(start, anchor), max(end, anchor)
    while _words(sentences, start, end) > max_words:
        if anchor - start >= end - anchor:
            start += 1
        else:
            end -= 1
    while _words(sentences, start, end) < min_words:
        grew = False
        if start > 0 and _words(sentences, start - 1, end) <= max_words:
            start, grew = start - 1, True
        elif end < len(sentences) - 1 and _words(sentences, start, end + 1) <= max_words:
            end, grew = end + 1, True
        if not grew:
            return None
    return start, end


def validate(
    items: list[dict[str, Any]],
    sentences: list[Sentence],
    window: list[Sentence],
    category_ids: set,
    max_words: int,
    min_words: int,
    stats: Counter,
) -> list[Passage]:
    lo, hi = window[0].idx, window[-1].idx
    passages = []
    for item in items:
        stats["proposed"] += 1
        try:
            start, end = int(item.get("start")), int(item.get("end"))
        except (TypeError, ValueError):
            stats["dropped_bad_range"] += 1
            continue
        if start > end:
            start, end = end, start
        evidence = str(item.get("evidence", "")).strip()
        anchor = find_evidence(evidence, sentences, lo, hi)
        if anchor is None:
            stats["dropped_evidence_not_found"] += 1
            continue
        repaired = False
        if not (lo <= start <= hi and lo <= end <= hi) or not (start <= anchor <= end):
            length = max(0, min(end, hi) - max(start, lo))
            start, end = anchor, min(anchor + length, hi)
            repaired = True
            stats["repaired"] += 1
        fitted = fit_range(sentences, start, end, anchor, max_words, min_words)
        if fitted is None:
            stats["dropped_length"] += 1
            continue
        start, end = fitted
        cats = [c for c in item.get("categories", []) if c in category_ids][:3]
        stats["unknown_categories"] += len(item.get("categories", [])) - len(cats)
        targets = [str(t).strip() for t in item.get("targets", []) if str(t).strip()][:5]
        passages.append(
            Passage(
                start=start,
                end=end,
                text=" ".join(s.text for s in sentences[start : end + 1]),
                word_count=_words(sentences, start, end),
                evidence=evidence,
                targets=targets,
                categories=cats,
                has_evaluation=bool(item.get("has_evaluation", True)),
                reason=str(item.get("reason", ""))[:300],
                repaired=repaired,
            )
        )
    return passages


def merge_and_cap(
    passages: list[Passage], sentences: list[Sentence], max_words: int, max_passages: int, stats: Counter
) -> list[Passage]:
    """Merge overlapping passages when the union fits the budget, otherwise keep the first."""
    kept: list[Passage] = []
    for p in sorted(passages, key=lambda x: (x.start, -x.word_count)):
        if kept and p.start <= kept[-1].end:
            last = kept[-1]
            start, end = last.start, max(last.end, p.end)
            if _words(sentences, start, end) <= max_words:
                kept[-1] = Passage(
                    start,
                    end,
                    " ".join(s.text for s in sentences[start : end + 1]),
                    _words(sentences, start, end),
                    last.evidence,
                    list(dict.fromkeys(last.targets + p.targets))[:5],
                    list(dict.fromkeys(last.categories + p.categories))[:3],
                    last.has_evaluation or p.has_evaluation,
                    last.reason,
                    "llm",
                    last.repaired or p.repaired,
                )
                stats["merged"] += 1
            else:
                stats["dropped_overlap"] += 1
            continue
        kept.append(p)
    if len(kept) > max_passages:
        stats["dropped_cap"] += len(kept) - max_passages
        kept = sorted(sorted(kept, key=lambda x: (not x.has_evaluation, x.start))[:max_passages], key=lambda x: x.start)
    return kept


def random_controls(
    sentences: list[Sentence],
    taken: list[Passage],
    k: int,
    rng: random.Random,
    max_words: int,
    min_words: int,
    target_words: int = 150,
) -> list[Passage]:
    """Random contiguous passages not chosen by the model: a control set that measures selection bias."""
    blocked = {i for p in taken for i in range(p.start, p.end + 1)}
    out, attempts = [], 0
    while len(out) < k and attempts < 50:
        attempts += 1
        start = rng.randrange(len(sentences))
        end = start
        while end + 1 < len(sentences) and _words(sentences, start, end + 1) <= target_words:
            end += 1
        words = _words(sentences, start, end)
        span = set(range(start, end + 1))
        if words < min_words or words > max_words or span & blocked:
            continue
        blocked |= span
        out.append(
            Passage(
                start,
                end,
                " ".join(s.text for s in sentences[start : end + 1]),
                words,
                has_evaluation=False,
                selection="random",
                reason="random control passage",
            )
        )
    return out


def control_rng(seed: int, article_id: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha1(f"{seed}:{article_id}".encode()).digest()[:8], "big"))


__all__ = [
    "Passage",
    "SCHEMA_NAME",
    "build_prompt",
    "control_rng",
    "find_evidence",
    "fit_range",
    "merge_and_cap",
    "parse_response",
    "passage_id",
    "random_controls",
    "response_schema",
    "split_sentences",
    "validate",
    "windows",
]
