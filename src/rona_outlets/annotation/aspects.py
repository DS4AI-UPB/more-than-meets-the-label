"""Step 2: extract aspects (target, category, opinion, polarity) and relations from a passage."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from rona_outlets.annotation.prompts import category_lines, parse_model_json, relation_lines

SCHEMA_NAME = "aspects"
NULL = "NULL"
POLARITIES = ("positive", "negative", "neutral")
OTHER_RELATION = "ALTA"
MAX_ASPECTS, MAX_RELATIONS = 12, 8
Span = tuple[str, int, int]

EXAMPLE_TEXT = (
    "Guvernul a aprobat majorarea TVA. Premierul a spus că măsura este dureroasă, dar necesară. "
    "Liderul opoziției, Ion Marinescu, a numit decizia „un jaf din buzunarele românilor”."
)
EXAMPLE_ANSWER = {
    "aspects": [
        {"term": "Guvernul", "opinion": "NULL", "polarity": "neutral", "category": "FISCAL_BUGET", "new_category": ""},
        {
            "term": "măsura",
            "opinion": "necesară",
            "polarity": "positive",
            "category": "FISCAL_BUGET",
            "new_category": "",
        },
        {
            "term": "decizia",
            "opinion": "un jaf din buzunarele românilor",
            "polarity": "negative",
            "category": "FISCAL_BUGET",
            "new_category": "",
        },
    ],
    "relations": [
        {"head": "Premierul", "tail": "măsura", "phrase": "o consideră necesară", "relation": "EVALUEAZA_POZITIV"},
        {"head": "Ion Marinescu", "tail": "decizia", "phrase": "o numește jaf", "relation": "EVALUEAZA_NEGATIV"},
        {"head": "Ion Marinescu", "tail": "opoziției", "phrase": "este liderul", "relation": "AFILIAT_LA"},
    ],
}

_CHAR_CLASSES = {
    c: cls for cls, chars in (("[aăâ]", "aăâ"), ("[iî]", "iî"), ("[sșş]", "sșş"), ("[tțţ]", "tțţ")) for c in chars
}


def span_pattern(phrase: str) -> re.Pattern | None:
    words = re.findall(r"[^\W_]+", phrase.lower())
    if not words:
        return None
    word_res = ["".join(_CHAR_CLASSES.get(c, re.escape(c)) for c in w) for w in words]
    return re.compile(r"(?<!\w)" + r"[\W_]+".join(word_res) + r"(?!\w)", re.IGNORECASE)


def locate(text: str, phrase: Any, near: int | None = None) -> Span | None:
    if not isinstance(phrase, str) or phrase.strip().upper() in ("", NULL, "NONE", "N/A"):
        return NULL, -1, -1
    pattern = span_pattern(phrase)
    matches = [(m.start(), m.end()) for m in pattern.finditer(text)] if pattern else []
    if not matches:
        return None
    start, end = min(matches, key=lambda m: abs(m[0] - near)) if near is not None else matches[0]
    return text[start:end], start, end


def clean_label(value: Any, max_len: int = 40) -> str:
    if not isinstance(value, str):
        return ""
    value = " ".join(value.split()).strip(" .,:;\"'„”")
    return "" if value.upper() in ("", NULL, "NONE", "N/A", "-") else value[:max_len]


def response_schema(category_ids: list[str], relation_ids: list[str]) -> dict[str, Any]:
    aspect = {
        "type": "object",
        "properties": {
            "term": {"type": "string"},
            "opinion": {"type": "string"},
            "polarity": {"type": "string", "enum": list(POLARITIES)},
            "category": {"type": "string", "enum": category_ids},
            "new_category": {"type": "string"},
        },
        "required": ["term", "opinion", "polarity", "category", "new_category"],
    }
    relation = {
        "type": "object",
        "properties": {
            "head": {"type": "string"},
            "tail": {"type": "string"},
            "phrase": {"type": "string"},
            "relation": {"type": "string", "enum": relation_ids + [OTHER_RELATION]},
        },
        "required": ["head", "tail", "phrase", "relation"],
    }
    return {
        "type": "object",
        "properties": {
            "aspects": {"type": "array", "items": aspect, "maxItems": MAX_ASPECTS},
            "relations": {"type": "array", "items": relation, "maxItems": MAX_RELATIONS},
        },
        "required": ["aspects", "relations"],
    }


def build_prompt(template: str, taxonomy: dict[str, Any], text: str, title: str = "") -> str:
    return template.format(
        categories=category_lines(taxonomy),
        relations=relation_lines(taxonomy),
        example_text=EXAMPLE_TEXT,
        example_json=json.dumps(EXAMPLE_ANSWER, ensure_ascii=False),
        title=title.strip() or "(none)",
        passage=text,
    )


def extract_json_object(raw: str) -> dict[str, Any]:
    data = parse_model_json(raw)
    if not isinstance(data, dict):
        raise ValueError("model output is not a JSON object")
    return data


def _overlap(a: Span, b: Span) -> bool:
    return a[1] < b[2] and b[1] < a[2]


def cap_lists(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    if isinstance(out.get("aspects"), list):
        out["aspects"] = out["aspects"][:MAX_ASPECTS]
    if isinstance(out.get("relations"), list):
        out["relations"] = out["relations"][:MAX_RELATIONS]
    return out


def validate(
    data: dict[str, Any], text: str, category_ids: set, relation_ids: set, stats: Counter
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    aspects, seen = [], set()
    for item in data.get("aspects", []) if isinstance(data.get("aspects"), list) else []:
        if not isinstance(item, dict):
            continue
        stats["aspects_proposed"] += 1
        category, polarity = item.get("category"), item.get("polarity")
        if category not in category_ids:
            stats["aspects_dropped_unknown_category"] += 1
            continue
        if polarity not in POLARITIES:
            stats["aspects_dropped_bad_polarity"] += 1
            continue
        opinion = locate(text, item.get("opinion"))
        if opinion is None:
            stats["opinions_not_found"] += 1
            opinion = (NULL, -1, -1)
        aspect = locate(text, item.get("term"), near=opinion[1] if opinion[1] >= 0 else None)
        if aspect is None:
            stats["aspects_dropped_not_found"] += 1
            continue
        if aspect[0] == NULL and opinion[0] == NULL:
            stats["aspects_dropped_empty"] += 1
            continue
        key = (aspect[1], aspect[2], category, opinion[1], opinion[2], polarity)
        if key in seen:
            continue
        seen.add(key)
        aspects.append(
            {
                "aspect_term": aspect[0],
                "aspect_start": aspect[1],
                "aspect_end": aspect[2],
                "category": category,
                "opinion_term": opinion[0],
                "opinion_start": opinion[1],
                "opinion_end": opinion[2],
                "polarity": polarity,
                "new_category": clean_label(item.get("new_category")),
            }
        )
    relations, seen = [], set()
    for item in data.get("relations", []) if isinstance(data.get("relations"), list) else []:
        if not isinstance(item, dict):
            continue
        stats["relations_proposed"] += 1
        relation = item.get("relation")
        if relation not in relation_ids and relation != OTHER_RELATION:
            stats["relations_dropped_unknown"] += 1
            continue
        head = locate(text, item.get("head"))
        tail = locate(text, item.get("tail"), near=head[1] if head and head[1] >= 0 else None)
        if head is None or tail is None or head[0] == NULL or tail[0] == NULL:
            stats["relations_dropped_not_found"] += 1
            continue
        if _overlap(head, tail):
            stats["relations_dropped_self"] += 1
            continue
        key = (head[1], head[2], relation, tail[1], tail[2])
        if key in seen:
            continue
        seen.add(key)
        relations.append(
            {
                "head": head[0],
                "head_start": head[1],
                "head_end": head[2],
                "relation": relation,
                "tail": tail[0],
                "tail_start": tail[1],
                "tail_end": tail[2],
                "phrase": clean_label(item.get("phrase"), 60),
            }
        )
    stats["aspects_kept"] += len(aspects)
    stats["relations_kept"] += len(relations)
    return aspects, relations
