"""Durable file reading and writing."""

from __future__ import annotations

import csv
import json
import logging
import os
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger("rona_outlets")

csv.field_size_limit(2**31 - 1)


def atomic_write_text(path: str | Path, text: str, newline: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline=newline) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def atomic_write_json(path: str | Path, data: Any) -> Path:
    return atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json(path: str | Path) -> Any:
    try:
        return load_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def iter_csv(path: str | Path) -> Iterator[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def count_rows(path: str | Path) -> int:
    with open(path, newline="", encoding="utf-8") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)


def csv_header(path: str | Path) -> list[str]:
    with open(path, newline="", encoding="utf-8") as f:
        return next(csv.reader(f), [])


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    path = Path(path)
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                log.warning("%s line %d: not JSON (half-written last line?), skipped", path.name, n)


class JsonlWriter:
    def __init__(self, path: str | Path, sync_every: int = 20):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")
        self.sync_every, self._n = sync_every, 0

    def write(self, record: dict) -> None:
        self.write_line(json.dumps(record, ensure_ascii=False))

    def write_line(self, line: str) -> None:
        self._f.write(line.rstrip("\n") + "\n")
        self._f.flush()
        self._n += 1
        if self._n % self.sync_every == 0:
            os.fsync(self._f.fileno())

    def close(self) -> None:
        if not self._f.closed:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def repair_jsonl(path: str | Path, key: str | None = None) -> tuple[int, int, int]:
    path = Path(path)
    if not path.exists():
        return 0, 0, 0
    raw = path.read_text(encoding="utf-8", errors="replace")
    kept, bad, seen, dups = [], [], set(), 0
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            bad.append(line)
            continue
        k = record.get(key) if key and isinstance(record, dict) else None
        if k is not None and k in seen:
            dups += 1
            continue
        if k is not None:
            seen.add(k)
        kept.append(line)
    if bad or dups or (raw and not raw.endswith("\n")):
        atomic_write_text(path, "".join(line + "\n" for line in kept))
        if bad:
            q = path.with_name(f"{path.stem}.corrupt-{datetime.now():%Y%m%d-%H%M%S}.jsonl")
            q.write_text("\n".join(bad) + "\n", encoding="utf-8")
        if bad or dups:
            log.warning(
                "repaired %s: kept %d records, removed %d incomplete and %d duplicate",
                path.name,
                len(kept),
                len(bad),
                dups,
            )
    return len(kept), len(bad), dups
