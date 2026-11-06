"""The measuring instrument: versioned prompt files (config/prompts/<name>.txt) and the label scheme."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rona_outlets.utils.hashing import file_digest


def load_prompt(prompts_dir: str | Path, name: str) -> str:
    path = Path(prompts_dir) / f"{name}.txt"
    if not path.exists():
        available = sorted(p.stem for p in Path(prompts_dir).glob("*.txt"))
        raise FileNotFoundError(f"prompt {name!r} not found in {prompts_dir}; available: {', '.join(available)}")
    return path.read_text(encoding="utf-8")


def prompt_digest(prompts_dir: str | Path, name: str) -> str:
    return file_digest(Path(prompts_dir) / f"{name}.txt")


def category_lines(taxonomy: dict[str, Any]) -> str:
    return "\n".join(
        f"- {c['id']}: {c['name_en']} - {c['definition'].split('. ')[0].rstrip('.')}." for c in taxonomy["categories"]
    )


def relation_lines(taxonomy: dict[str, Any]) -> str:
    return "\n".join(f"- {r['id']}: {r['definition']}" for r in taxonomy["relations"])


_THOUGHT_RE = re.compile(r"<\|channel\>thought.*?<channel\|>|<think>.*?</think>", re.DOTALL)


def parse_model_json(raw: str) -> Any:
    """The JSON value of a model answer, without reasoning traces or code fences."""
    text = _THOUGHT_RE.sub("", raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise ValueError("no JSON object in model output") from None
        return json.loads(m.group(0))
