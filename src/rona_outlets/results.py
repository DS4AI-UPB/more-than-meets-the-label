"""Where the analyses write, and how reporting reads it back."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rona_outlets.utils.hashing import jsonable
from rona_outlets.utils.io import load_json


@dataclass(frozen=True)
class ResultStore:
    root: Path

    def folder(self, analysis: str) -> Path:
        d = Path(self.root) / analysis
        d.mkdir(parents=True, exist_ok=True)
        return d

    def path(self, analysis: str, name: str) -> Path:
        return Path(self.root) / analysis / name

    def write(self, analysis: str, name: str, df: pd.DataFrame) -> Path:
        p = self.folder(analysis) / f"{name}.csv"
        df.to_csv(p, index=False, encoding="utf-8")
        return p

    def write_json(self, analysis: str, name: str, obj: Any) -> Path:
        p = self.folder(analysis) / f"{name}.json"
        p.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def has(self, analysis: str, name: str) -> bool:
        return (Path(self.root) / analysis / f"{name}.csv").exists() or (
            Path(self.root) / analysis / f"{name}.json"
        ).exists()

    def read(self, analysis: str, name: str) -> pd.DataFrame:
        p = Path(self.root) / analysis / f"{name}.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found: run `rona-outlets run --only {analysis}` first")
        return pd.read_csv(p, encoding="utf-8", keep_default_na=False, na_values=[""])

    def read_json(self, analysis: str, name: str) -> Any:
        p = Path(self.root) / analysis / f"{name}.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found: run `rona-outlets run --only {analysis}` first")
        return load_json(p)
