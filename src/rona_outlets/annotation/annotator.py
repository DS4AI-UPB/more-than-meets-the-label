"""One article through both steps: passages, then the targets of each passage."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from rona_outlets.annotation import aspects as A
from rona_outlets.annotation import passages as P
from rona_outlets.annotation.client import ChatModel
from rona_outlets.annotation.prompts import load_prompt, prompt_digest
from rona_outlets.config import Settings
from rona_outlets.outlets import OutletRegistry
from rona_outlets.text.masking import strip_outlet_from_titles
from rona_outlets.utils.hashing import file_digest
from rona_outlets.utils.io import load_json


@dataclass
class Instrument:
    passage_template: str
    aspect_template: str
    taxonomy: dict[str, Any]
    max_passages: int
    max_words: int
    min_words: int
    window_words: int
    random_control: int
    seed: int
    identity: dict[str, Any] = field(default_factory=dict)
    title_domains: tuple[str, ...] = ()

    @classmethod
    def from_settings(cls, s: Settings) -> Instrument:
        a, p = s.annotation, s.annotation.passages
        prompts, tax = s.path("prompts"), s.path("taxonomy")
        identity = {
            "model": a.model,
            "structured": a.structured,
            "temperature": a.temperature,
            "seed": a.seed,
            "max_tokens": a.max_tokens,
            "chat_template_kwargs": dict(a.chat_template_kwargs),
            "passage_prompt": {"name": p.prompt, "sha256": prompt_digest(prompts, p.prompt)},
            "aspect_prompt": {"name": a.aspects.prompt, "sha256": prompt_digest(prompts, a.aspects.prompt)},
            "taxonomy_sha256": file_digest(tax),
            "passages": asdict(p),
            "passages_from": a.passages_from,
            "mask_titles": a.mask_titles,
        }
        domains: tuple[str, ...] = ()
        if a.mask_titles:
            domains = tuple(OutletRegistry.of(s).groups())
        return cls(
            passage_template=load_prompt(prompts, p.prompt),
            aspect_template=load_prompt(prompts, a.aspects.prompt),
            taxonomy=load_json(tax),
            max_passages=p.max_passages,
            max_words=p.max_words,
            min_words=p.min_words,
            window_words=p.window_words,
            random_control=p.random_control,
            seed=a.seed,
            identity=identity,
            title_domains=domains,
        )

    def __post_init__(self) -> None:
        self.category_set = {c["id"] for c in self.taxonomy["categories"]}
        self.category_list = [c["id"] for c in self.taxonomy["categories"]]
        self.relation_list = [r["id"] for r in self.taxonomy["relations"]]
        self.passage_schema = P.response_schema(sorted(self.category_set), self.max_passages)
        self.aspect_schema = A.response_schema(self.category_list, self.relation_list)

    def title(self, title: str) -> str:
        if not self.title_domains or not title:
            return title
        return strip_outlet_from_titles(pd.Series([title]), self.title_domains).iloc[0]

    def passage_prompts(self, text: str, title: str) -> list[str]:
        title = self.title(title)
        sentences = P.split_sentences(text)
        return [
            P.build_prompt(
                self.passage_template, w, title, self.taxonomy, self.max_passages, self.max_words, self.min_words
            )
            for w in P.windows(sentences, self.window_words)
        ]

    def aspect_prompt(self, passage_text: str, title: str) -> str:
        return A.build_prompt(self.aspect_template, self.taxonomy, passage_text, title)


def _usage(replies: list) -> dict[str, int]:
    return {
        "calls": len(replies),
        "prompt_tokens": sum(r.prompt_tokens for r in replies),
        "completion_tokens": sum(r.completion_tokens for r in replies),
        "truncated": sum(r.finish_reason == "length" for r in replies),
    }


def select_passages(
    model: ChatModel, ins: Instrument, article_id: str, text: str, title: str, random_control: bool
) -> tuple[list[P.Passage], Counter, list]:
    """Step 1 for one article: (passages, validation counters, replies)."""
    stats: Counter = Counter()
    replies = []
    sentences = P.split_sentences(text)
    if not sentences:
        return [], stats, replies
    passages: list[P.Passage] = []
    for window in P.windows(sentences, ins.window_words):
        prompt = P.build_prompt(
            ins.passage_template, window, title, ins.taxonomy, ins.max_passages, ins.max_words, ins.min_words
        )
        reply = model.complete(prompt, ins.passage_schema, P.SCHEMA_NAME)
        replies.append(reply)
        try:
            items = P.parse_response(reply.text)[: ins.max_passages]
        except (ValueError, TypeError):
            stats["invalid_json"] += 1
            continue
        passages += P.validate(items, sentences, window, ins.category_set, ins.max_words, ins.min_words, stats)
    passages = P.merge_and_cap(passages, sentences, ins.max_words, ins.max_passages, stats)
    if random_control and ins.random_control:
        rng = P.control_rng(ins.seed, article_id)
        passages += P.random_controls(sentences, passages, ins.random_control, rng, ins.max_words, ins.min_words)
    stats["kept"] += len(passages)
    return passages, stats, replies


def extract_aspects(
    model: ChatModel, ins: Instrument, passage_text: str, title: str
) -> tuple[list[dict], list[dict], Counter, str, Any]:
    stats: Counter = Counter()
    reply = model.complete(ins.aspect_prompt(passage_text, title), ins.aspect_schema, A.SCHEMA_NAME)
    try:
        data = A.cap_lists(A.extract_json_object(reply.text))
    except (ValueError, TypeError):
        stats["invalid_json"] += 1
        return [], [], stats, "invalid_json", reply
    aspects, relations = A.validate(data, passage_text, ins.category_set, set(ins.relation_list), stats)
    return aspects, relations, stats, "ok", reply


PASSAGE_FIELDS = (
    "passage_id",
    "sentence_start",
    "sentence_end",
    "text",
    "word_count",
    "evidence",
    "targets",
    "categories",
    "has_evaluation",
    "reason",
    "selection",
    "repaired",
)


def annotate_article(
    model: ChatModel,
    ins: Instrument,
    article: dict[str, str],
    random_control: bool,
    given_passages: list[dict] | None = None,
) -> dict:
    started = time.time()
    aid, text = article["article_id"], article["text"]
    title = ins.title(article.get("title", ""))
    if given_passages is None:
        passages, sel_stats, sel_replies = select_passages(model, ins, aid, text, title, random_control)
        chosen = []
        for p in passages:
            d = asdict(p)
            start, end = d.pop("start"), d.pop("end")
            chosen.append(
                {"passage_id": P.passage_id(aid, start, end), "sentence_start": start, "sentence_end": end, **d}
            )
    else:
        chosen = [{k: p[k] for k in PASSAGE_FIELDS if k in p} for p in given_passages]
        sel_stats, sel_replies = Counter(given=len(chosen)), []
    out_passages, ext_replies, ext_stats = [], [], Counter()
    for p in chosen:
        aspects, relations, stats, status, reply = extract_aspects(model, ins, p["text"], title)
        ext_stats.update(stats)
        ext_replies.append(reply)
        out_passages.append(
            {
                **p,
                "aspects": aspects,
                "relations": relations,
                "extraction": {"status": status, "finish_reason": reply.finish_reason},
            }
        )
    return {
        "article_id": aid,
        "outlet": article.get("outlet", ""),
        "status": "ok",
        "random_control": bool(random_control),
        "passages": out_passages,
        "selection": {
            "windows": len(sel_replies),
            "finish_reasons": [r.finish_reason for r in sel_replies],
            "stats": dict(sel_stats),
        },
        "extraction_stats": dict(ext_stats),
        "usage": _usage(sel_replies + ext_replies),
        "seconds": round(time.time() - started, 2),
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
