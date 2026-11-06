"""A rule-based stand-in for the language model, answering the same prompts in the same JSON."""

from __future__ import annotations

import json
import re
import zlib

from rona_outlets.annotation.client import Reply
from rona_outlets.text.normalize import strip_diacritics

LEXICON = {
    "Guvernul": "GUVERNARE",
    "Primăria": "GUVERNARE",
    "partidul": "POLITICA_ALEGERI",
    "Parlamentul": "PARLAMENT_LEGISLATIE",
    "procurorii": "JUSTITIE_CORUPTIE",
    "Tribunalul": "JUSTITIE_CORUPTIE",
    "Poliția": "ORDINE_PUBLICA",
    "economia": "ECONOMIE",
    "bugetul": "FISCAL_BUGET",
    "autostrada": "INFRASTRUCTURA",
    "centrala": "ENERGIE_MEDIU",
    "Comisia Europeană": "RELATII_EXTERNE_UE",
    "NATO": "APARARE_SECURITATE",
    "Rusia": "RUSIA_UCRAINA",
    "spitalul": "SANATATE",
    "profesorii": "EDUCATIE",
    "pensionarii": "SOCIETATE",
    "suveranitatea": "SUVERANITATE_IDENTITATE",
    "Biserica": "RELIGIE_VALORI",
    "televiziunea": "MEDIA_INFORMARE",
    "cercetătorii": "STIINTA_TEHNOLOGIE",
    "festivalul": "ALTELE",
}
NEGATIVE = ("un dezastru", "o rușine", "un eșec total", "corupt", "scandalos")
POSITIVE = ("un succes", "remarcabil", "o reușită", "lăudabil")

_PATTERNS = {t: re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)", re.IGNORECASE) for t in LEXICON}


def _coin(text: str, salt: str) -> float:
    return zlib.crc32(f"{salt}:{text}".encode()) / 2**32


def _opinion(sentence: str) -> tuple[str, str]:
    low = sentence.lower()
    for w in NEGATIVE:
        if w in low:
            return w, "negative"
    for w in POSITIVE:
        if w in low:
            return w, "positive"
    return "NULL", "neutral"


class RuleBasedModel:
    name = "rule-based"

    def check(self) -> dict:
        return {"version": "rule-based stand-in"}

    def complete(self, prompt: str, schema: dict, schema_name: str = "answer") -> Reply:
        answer = self._passages(prompt) if schema_name == "passages" else self._aspects(prompt)
        text = json.dumps(answer, ensure_ascii=False)
        finish = "stop"
        if _coin(prompt, "truncate") < 0.01:
            text, finish = text[: len(text) // 2], "length"
        return Reply(text, finish, len(prompt) // 4, len(text) // 4)

    def _passages(self, prompt: str) -> dict:
        body = prompt.split("ARTICLE SENTENCES:\n", 1)[-1]
        out = []
        for line in body.splitlines():
            m = re.match(r"^\[(\d+)\] (.*)$", line)
            if not m:
                continue
            idx, sentence = int(m.group(1)), m.group(2)
            found = [t for t, p in _PATTERNS.items() if p.search(sentence)]
            if not found:
                continue
            words = sentence.split()
            evidence = " ".join(words[: min(len(words), 10)])
            if _coin(sentence, "diacritics") < 0.3:
                evidence = strip_diacritics(evidence)
            drift = 2 if _coin(sentence, "drift") < 0.05 else 0
            opinion, _ = _opinion(sentence)
            out.append(
                {
                    "evidence": evidence,
                    "start": idx + drift,
                    "end": idx + drift,
                    "targets": found[:5],
                    "categories": list(dict.fromkeys(LEXICON[t] for t in found))[:3],
                    "has_evaluation": opinion != "NULL",
                    "reason": "mentions " + ", ".join(found[:2]),
                }
            )
            if len(out) == 5:
                break
        return {"passages": out}

    def _aspects(self, prompt: str) -> dict:
        passage = prompt.rsplit("PASSAGE:\n", 1)[-1]
        aspects, relations, previous = [], [], None
        for sentence in re.split(r"(?<=[.!?])\s+", passage):
            opinion, polarity = _opinion(sentence)
            in_sentence = []
            for t, p in _PATTERNS.items():
                m = p.search(sentence)
                if m:
                    surface = m.group(0)
                    if _coin(sentence + t, "case") < 0.2:
                        surface = surface.lower()
                    in_sentence.append(surface)
                    aspects.append(
                        {
                            "term": surface,
                            "opinion": opinion,
                            "polarity": polarity,
                            "category": LEXICON[t],
                            "new_category": "evenimente culturale" if LEXICON[t] == "ALTELE" else "",
                        }
                    )
            if in_sentence and previous and previous.lower() != in_sentence[0].lower() and polarity != "neutral":
                relations.append(
                    {
                        "head": previous,
                        "tail": in_sentence[0],
                        "phrase": "critică" if polarity == "negative" else "laudă",
                        "relation": "EVALUEAZA_NEGATIV" if polarity == "negative" else "EVALUEAZA_POZITIV",
                    }
                )
            previous = in_sentence[0] if in_sentence else previous
        return {"aspects": aspects, "relations": relations}
