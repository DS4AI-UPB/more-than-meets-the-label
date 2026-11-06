"""A stand-in for `vllm serve`: the OpenAI-compatible endpoints the annotation client uses (/health, /version,
/v1/models, /v1/chat/completions), answering with the rule-based model. Used by the tests of the HTTP client and
to try hpc/annotate.sbatch without a GPU:

    python tests/mock_vllm.py --port 8000 --model google/gemma-4-31B-it [--fail-every 7] [--refuse-schema]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rona_outlets.annotation.fake import RuleBasedModel  # noqa: E402


class State:
    def __init__(self, model: str, fail_every: int = 0, refuse_schema: bool = False):
        self.model, self.fail_every, self.refuse_schema = model, fail_every, refuse_schema
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        self.fake = RuleBasedModel()


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _send(self, code: int, obj) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send(200, {})
            elif self.path == "/version":
                self._send(200, {"version": "mock-0.0"})
            elif self.path == "/v1/models":
                self._send(200, {"data": [{"id": state.model}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with state.lock:
                state.requests.append(body)
                n = len(state.requests)
            if body.get("model") != state.model:
                return self._send(404, {"error": f"model {body.get('model')} not served"})
            fmt = body.get("response_format", {})
            if state.refuse_schema and fmt.get("type") == "json_schema":
                return self._send(400, {"error": "json_schema not supported"})
            if state.fail_every and n % state.fail_every == 0:
                return self._send(503, {"error": "busy"})
            name = fmt.get("json_schema", {}).get("name", "answer")
            prompt = body["messages"][0]["content"]
            if name == "probe":
                text, finish, pt, ct = '{"ok": true}', "stop", 10, 4
            else:
                r = state.fake.complete(prompt, fmt.get("json_schema", {}).get("schema", {}), name)
                text, finish, pt, ct = r.text, r.finish_reason, r.prompt_tokens, r.completion_tokens
            choice = {"message": {"role": "assistant", "content": text}, "finish_reason": finish}
            if body.get("logprobs"):  # tokens of four characters, each certain (the stand-in has no doubts)
                pieces = [text[i : i + 4] for i in range(0, len(text), 4)]
                choice["logprobs"] = {
                    "content": [
                        {"token": t, "logprob": 0.0, "top_logprobs": [{"token": t, "logprob": 0.0}]} for t in pieces
                    ]  # fmt: skip
                }
            self._send(200, {"choices": [choice], "usage": {"prompt_tokens": pt, "completion_tokens": ct}})

    return Handler


def serve(port: int, state: State) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--fail-every", type=int, default=0)
    ap.add_argument("--refuse-schema", action="store_true")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(State(a.model, a.fail_every, a.refuse_schema)))
    srv.serve_forever()
