"""One shard of the annotation (``rona-outlets annotate run --shard I/N``), resumable at any point."""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from rona_outlets.annotation.annotator import Instrument, annotate_article
from rona_outlets.annotation.client import ChatModel, LLMError
from rona_outlets.annotation.scope import RunFolder, check_unchanged, shard_of
from rona_outlets.config import Settings
from rona_outlets.data import schema as S
from rona_outlets.utils.io import JsonlWriter, atomic_write_json, repair_jsonl

log = logging.getLogger("rona_outlets")


@dataclass
class ShardResult:
    shard: int
    shards: int
    todo: int
    done: int = 0
    errors: int = 0
    stopped: str = ""


def parse_shard(text: str) -> tuple[int, int]:
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise ValueError(f"--shard {text!r}: expected I/N, e.g. 0/8") from None
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f"--shard {text!r}: need 0 <= I < N")
    return i, n


def load_texts(articles_csv: Path, ids: set[str], chunksize: int = 20_000) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    cols = ["article_id", "outlet", "title", "text"]
    for chunk in pd.read_csv(articles_csv, dtype=str, keep_default_na=False, usecols=cols, chunksize=chunksize):
        sel = chunk[chunk["article_id"].isin(ids)]
        for r in sel.itertuples(index=False):
            out[r.article_id] = {"article_id": r.article_id, "outlet": r.outlet, "title": r.title, "text": r.text}
    return out


class _Stop:
    def __init__(self, max_minutes: float | None):
        self.reason = ""
        self.deadline = time.time() + max_minutes * 60 if max_minutes else None
        self._lock = threading.Lock()

    def set(self, reason: str) -> None:
        with self._lock:
            self.reason = self.reason or reason

    def check(self) -> bool:
        if self.deadline and time.time() > self.deadline:
            self.set("time")
        return bool(self.reason)


def run_shard(
    settings: Settings,
    model: ChatModel,
    shard: int = 0,
    shards: int = 1,
    limit: int = 0,
    max_minutes: float | None = None,
    check_server: bool = True,
) -> ShardResult:
    folder = RunFolder.of(settings)
    check_unchanged(settings, folder)
    ins = Instrument.from_settings(settings)
    scope = folder.scope()
    mine = scope[[shard_of(a, shards) == shard for a in scope["article_id"]]]
    part, done_file = folder.part(shard, shards), folder.done_file(shard, shards)
    repair_jsonl(part, key=None)
    done = folder.done_ids()
    todo = mine[~mine["article_id"].isin(done)]
    if limit:
        todo = todo.head(limit)
    res = ShardResult(shard, shards, len(todo))
    log.info(
        "shard %d/%d: %d articles in the shard, %d already done, %d to do",
        shard,
        shards,
        len(mine),
        len(mine) - len(mine[~mine["article_id"].isin(done)]),
        len(todo),
    )
    if not len(todo):
        return res
    server = model.check() if check_server else {}
    job = {
        "shard": f"{shard}/{shards}",
        "host": socket.gethostname(),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "server": server,
        "server_setup": os.environ.get("RONA_SERVER", ""),
        "todo": len(todo),
    }
    with JsonlWriter(folder.root / "jobs.jsonl", sync_every=1) as jobs:
        jobs.write({**job, "event": "start", "time": _now()})
    texts = load_texts(S.articles_path(settings), set(todo["article_id"]))
    controls = dict(zip(todo["article_id"], todo["random_control"].astype(int)))
    given: dict[str, list[dict]] | None = None
    if settings.annotation.passages_from:
        given = RunFolder.of(settings, settings.annotation.passages_from).passages_of(set(todo["article_id"]))
        log.info("re-reading the passages of %s: %d articles", settings.annotation.passages_from, len(given))

    stop = _Stop(max_minutes)
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, lambda *_: stop.set("signal"))
    progress_path = folder.progress / f"shard-{shard:03d}-of-{shards:03d}.json"
    started, tokens = time.time(), 0
    queue = iter(todo["article_id"].tolist())
    in_flight: dict[Future, str] = {}
    concurrency = max(1, settings.annotation.concurrency)
    try:
        with (
            ThreadPoolExecutor(max_workers=concurrency) as pool,
            JsonlWriter(part) as out,
            JsonlWriter(done_file, sync_every=20) as done_out,
            JsonlWriter(folder.errors, sync_every=1) as errors,
        ):

            def submit_more() -> None:
                while len(in_flight) < concurrency and not stop.check():
                    aid = next(queue, None)
                    if aid is None:
                        return
                    if aid not in texts or (given is not None and aid not in given):
                        where = (
                            "articles.csv"
                            if aid not in texts
                            else f"the records of {settings.annotation.passages_from}"
                        )
                        errors.write({"article_id": aid, "error": f"not in {where}", "time": _now()})
                        res.errors += 1
                        continue
                    passages = given[aid] if given is not None else None
                    fut = pool.submit(annotate_article, model, ins, texts[aid], bool(controls[aid]), passages)
                    in_flight[fut] = aid

            submit_more()
            while in_flight:
                finished, _ = wait(list(in_flight), timeout=30, return_when=FIRST_COMPLETED)
                for fut in finished:
                    aid = in_flight.pop(fut)
                    try:
                        record = fut.result()
                    except LLMError as exc:
                        errors.write({"article_id": aid, "error": str(exc)[:500], "time": _now()})
                        res.errors += 1
                        continue
                    record["source"] = settings.annotation.source
                    out.write(record)
                    done_out.write_line(aid)
                    res.done += 1
                    tokens += record["usage"]["completion_tokens"]
                    if res.done % 25 == 0 or res.done == len(todo):
                        _progress(progress_path, res, started, tokens, len(todo))
                if res.errors >= 50 and res.done == 0:
                    stop.set("errors")
                    log.error("50 articles failed and none succeeded: is the server up? stopping (see errors.jsonl)")
                submit_more()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if limit and res.done + res.errors >= len(todo) and not stop.reason:
        res.stopped = "limit"
    else:
        res.stopped = stop.reason
    _progress(progress_path, res, started, tokens, len(todo))
    with JsonlWriter(folder.root / "jobs.jsonl", sync_every=1) as jobs:
        jobs.write(
            {**job, "event": "end", "time": _now(), "done": res.done, "errors": res.errors, "stopped": res.stopped}
        )
    log.info(
        "shard %d/%d: %d done, %d errors%s",
        shard,
        shards,
        res.done,
        res.errors,
        f", stopped ({res.stopped}); run again to continue" if res.stopped else "",
    )
    return res


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _progress(path: Path, res: ShardResult, started: float, tokens: int, todo: int) -> None:
    elapsed = max(time.time() - started, 1e-9)
    rate = res.done / elapsed * 3600
    atomic_write_json(
        path,
        {
            "shard": f"{res.shard}/{res.shards}",
            "updated": _now(),
            "done_this_job": res.done,
            "errors_this_job": res.errors,
            "todo_this_job": todo,
            "articles_per_hour": round(rate, 1),
            "completion_tokens_per_second": round(tokens / elapsed, 1),
            "hours_left_this_shard": round((todo - res.done - res.errors) / rate, 2) if rate else None,
            "stopped": res.stopped,
        },
    )
    log.info(
        "shard %d/%d: %d/%d articles | %.0f articles/h | %.0f tokens/s",
        res.shard,
        res.shards,
        res.done,
        todo,
        rate,
        tokens / elapsed,
    )
