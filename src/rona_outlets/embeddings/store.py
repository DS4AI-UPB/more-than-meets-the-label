"""data/embeddings/<name>/: what an encoder made of the corpus."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rona_outlets.config import Settings
from rona_outlets.utils.io import read_json


@dataclass(frozen=True)
class EmbeddingStore:
    root: Path

    @classmethod
    def of(cls, settings: Settings, name: str | None = None) -> EmbeddingStore:
        return cls(Path(settings.path("data")) / "embeddings" / (name or settings.embeddings.name))

    def has(self, what: str = "articles") -> bool:
        return (self.root / f"{what}.npy").exists() and (self.root / f"{what}.csv").exists()

    def load(self, what: str = "articles") -> tuple[pd.DataFrame, np.ndarray]:
        if not self.has(what):
            raise FileNotFoundError(f"no {what} embeddings in {self.root}: run `rona-outlets embed {what}`")
        ids = pd.read_csv(self.root / f"{what}.csv", dtype=str, keep_default_na=False)
        x = np.load(self.root / f"{what}.npy").astype(np.float32)
        if len(ids) != len(x):
            raise ValueError(f"{self.root}: {len(ids)} ids but {len(x)} vectors")
        return ids, x

    def save(self, what: str, ids: pd.DataFrame, x: np.ndarray) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        np.save(self.root / f"{what}.npy", np.asarray(x, dtype=np.float16))
        ids.to_csv(self.root / f"{what}.csv", index=False)

    def meta(self) -> dict:
        return read_json(self.root / "meta.json") or {}

    def article_matrix(self, article_ids: pd.Series) -> np.ndarray:
        ids, x = self.load("articles")
        pos = pd.Series(np.arange(len(ids)), index=ids["article_id"])
        missing = ~article_ids.isin(pos.index)
        if missing.any():
            raise KeyError(f"{int(missing.sum())} articles have no embedding: run `rona-outlets embed articles` again")
        return x[pos.loc[article_ids].to_numpy()]
