"""Stable identities of files, inputs and settings."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) else ("inf" if math.isinf(f) else f)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def file_digest(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def quick_fingerprint(paths: Iterable[str | Path], extra: Any = None) -> str:
    h = hashlib.sha1()
    for p in sorted(str(p) for p in paths):
        try:
            st = os.stat(p)
            h.update(f"{Path(p).name}|{st.st_size}|{st.st_mtime_ns}\n".encode())
        except FileNotFoundError:
            h.update(f"{Path(p).name}|missing\n".encode())
    h.update(json.dumps(extra, sort_keys=True, default=str).encode())
    return h.hexdigest()


def stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def fingerprint(paths: list[Path], settings: Any) -> str:
    h = hashlib.sha256()
    for p in sorted(map(Path, paths)):
        st = p.stat() if p.exists() else None
        h.update(f"{p}|{st.st_size if st else -1}|{int(st.st_mtime) if st else -1}".encode())
    h.update(json.dumps(jsonable(settings), sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]
