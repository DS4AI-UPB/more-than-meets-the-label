"""A chat client for an OpenAI-compatible server (vLLM), returning the model's raw text."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

from rona_outlets.config import AnnotationSettings

log = logging.getLogger("rona_outlets")


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class Reply:
    text: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatModel(Protocol):
    name: str

    def complete(self, prompt: str, schema: dict[str, Any], schema_name: str) -> Reply: ...

    def check(self) -> dict: ...


class OpenAICompatClient:
    """Thread-safe: each thread keeps its own HTTP session."""

    def __init__(self, settings: AnnotationSettings, base_url: str | None = None):

        self.s = settings
        self.model = settings.model
        self.base_url = (base_url or settings.base_url).rstrip("/")
        key = os.environ.get(settings.api_key_env, "") if settings.api_key_env else ""
        self.headers = {"Authorization": f"Bearer {key or 'none'}"}
        self._local = threading.local()

    @property
    def name(self) -> str:
        return self.model

    def _session(self):
        import requests

        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers.update(self.headers)
        return self._local.session

    def body(self, prompt: str, schema: dict[str, Any], schema_name: str) -> dict[str, Any]:
        b: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.s.temperature,
            "seed": self.s.seed,
            "max_tokens": self.s.max_tokens,
        }
        if self.s.structured == "json_schema":
            b["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            }
        elif self.s.structured == "json_object":
            b["response_format"] = {"type": "json_object"}
        if self.s.chat_template_kwargs:
            b["chat_template_kwargs"] = dict(self.s.chat_template_kwargs)
        return b

    def complete(self, prompt: str, schema: dict[str, Any], schema_name: str = "answer") -> Reply:
        import requests

        body = self.body(prompt, schema, schema_name)
        last = ""
        for attempt in range(1, self.s.retries + 1):
            try:
                r = self._session().post(f"{self.base_url}/chat/completions", json=body, timeout=self.s.timeout)
            except requests.RequestException as exc:
                last = f"{type(exc).__name__}: {exc}"
            else:
                if r.status_code == 200:
                    data = r.json()
                    choice = data["choices"][0]
                    usage = data.get("usage") or {}
                    return Reply(
                        text=choice["message"].get("content") or "",
                        finish_reason=choice.get("finish_reason") or "",
                        prompt_tokens=int(usage.get("prompt_tokens") or 0),
                        completion_tokens=int(usage.get("completion_tokens") or 0),
                    )
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code in (400, 401, 403, 404, 422):
                    raise LLMError(last)
            if attempt < self.s.retries:
                time.sleep(min(60, 5 * 2 ** (attempt - 1)))
        raise LLMError(f"{self.model}: no answer after {self.s.retries} attempts ({last})")

    def check(self) -> dict:
        """The server is up, serves the configured model, and accepts the structured-output request."""
        import requests

        try:
            r = self._session().get(f"{self.base_url}/models", timeout=30)
            served = [m.get("id") for m in r.json().get("data", [])]
        except (requests.RequestException, ValueError) as exc:
            raise LLMError(f"no OpenAI-compatible server at {self.base_url} ({exc})") from exc
        info: dict[str, Any] = {"base_url": self.base_url, "served": served}
        try:
            root = self.base_url.removesuffix("/v1")
            info["version"] = self._session().get(f"{root}/version", timeout=10).json().get("version")
        except (requests.RequestException, ValueError):
            info["version"] = None
        if served and self.model not in served:
            raise LLMError(f"{self.base_url} serves {served}, not {self.model!r} ([annotation] model)")
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        try:
            reply = self.complete('Return {"ok": true} as JSON.', schema, "probe")
            json.loads(reply.text)
        except LLMError as exc:
            raise LLMError(
                f"the server refused a {self.s.structured} request ({exc}); set [annotation] structured to what "
                "it supports, for the whole run"
            ) from exc
        except json.JSONDecodeError:
            log.warning("probe answer is not JSON: %r", reply.text[:200])
        log.info(
            "server %s ok (version %s): %s, structured output %s",
            self.base_url,
            info["version"],
            self.model,
            self.s.structured,
        )
        return info


def make_client(settings: AnnotationSettings, base_url: str | None = None) -> ChatModel:
    if settings.model == "rule-based":
        from rona_outlets.annotation.fake import RuleBasedModel

        return RuleBasedModel()
    return OpenAICompatClient(settings, base_url)
