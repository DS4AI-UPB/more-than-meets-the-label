"""Read and validate the tidy input tables (schema.py), attaching each outlet's group from the registry."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from rona_outlets.data import schema as S
from rona_outlets.outlets import OutletRegistry, attach_group
from rona_outlets.utils.io import count_rows

log = logging.getLogger("rona_outlets")


class DataError(ValueError):
    pass


def read_table(path: Path, table: S.TableSchema) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found ({table.description})")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in table.required if c not in df.columns]
    if missing:
        raise DataError(f"{path.name}: missing column(s) {missing}; required: {list(table.required)}")
    if "outlet" in df.columns:
        df["outlet"] = df["outlet"].str.strip().str.lower()
    return df


def publication_dates(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df.get("published_date", pd.Series("", index=df.index)), errors="coerce")


def analytic_data(settings, registry: OutletRegistry | None = None, split: dict | None = None) -> InputData:
    registry = registry or OutletRegistry.of(settings)
    sel = tuple(getattr(getattr(settings, "sample", None), "exclude", ()) or ())
    exclude = frozenset(registry.select(sel, strict=False)) if sel else frozenset()
    return InputData(settings.path("data"), registry, split=split, exclude=exclude)


def _selected(df: pd.DataFrame, include_controls: bool) -> pd.DataFrame:
    if include_controls or "selection" not in df.columns:
        return df
    return df[df["selection"] != S.RANDOM]


@dataclass
class InputData:
    """Lazy access to the input tables of one data folder."""

    data_dir: Path
    registry: OutletRegistry
    split: dict | None = None
    exclude: frozenset = frozenset()
    _cache: dict = field(default_factory=dict, repr=False)

    def with_all_outlets(self) -> InputData:
        return InputData(self.data_dir, self.registry, self.split, frozenset(), self._cache)

    def _filtered(self, key, df: pd.DataFrame) -> pd.DataFrame:
        if not self.exclude or "outlet" not in df.columns:
            return df
        fkey = (*key, "excluding", self.exclude)
        if fkey not in self._cache:
            self._cache[fkey] = df[~df["outlet"].isin(self.exclude)].reset_index(drop=True)
        return self._cache[fkey]

    def path(self, table: S.TableSchema, source: str | None = None) -> Path:
        return Path(self.data_dir) / table.filename(source)

    def has(self, table: S.TableSchema, source: str | None = None) -> bool:
        return self.path(table, source).exists()

    def _load(self, table: S.TableSchema, source: str | None = None) -> pd.DataFrame:
        key = (table.name, source)
        if key not in self._cache:
            df = read_table(self.path(table, source), table)
            try:
                df = attach_group(df, self.registry)
            except ValueError as exc:
                raise DataError(f"{self.path(table, source).name}: {exc}") from exc
            self._cache[key] = df
        return self._filtered(key, self._cache[key])

    def articles(self) -> pd.DataFrame:
        df = self._load(S.ARTICLES)
        return df.assign(word_count=pd.to_numeric(df["word_count"], errors="coerce"))

    def passages(self, include_controls: bool = False, with_text: bool = False) -> pd.DataFrame:
        df = _selected(self._load(S.PASSAGES), include_controls)
        if "suggested_categories" not in df.columns:
            df = df.assign(suggested_categories="")
        if with_text and "text" not in df.columns and self.has(S.PASSAGE_TEXTS):
            texts = read_table(self.path(S.PASSAGE_TEXTS), S.PASSAGE_TEXTS)
            df = df.merge(texts, on="passage_id", how="left")
        return df

    def optional_passages(self) -> pd.DataFrame | None:
        return self.passages() if self.has(S.PASSAGES) else None

    def mentions(self, source: str, include_controls: bool = False) -> pd.DataFrame:
        df = _selected(self._refined(source), include_controls)
        df = df.assign(**{c: "" for c in ("target",) if c not in df.columns})
        other = sorted(set(df["polarity"]) - set(S.POLARITIES))
        if other:
            log.warning("mentions_%s.csv: polarities outside %s: %s", source, S.POLARITIES, other)
        return df

    def _refined(self, source: str) -> pd.DataFrame:
        df = self._load(S.MENTIONS, source)
        if not self.split or "category_rule" in df.columns:
            return df
        key = ("mentions_refined", source, self.exclude)
        if key not in self._cache:
            from rona_outlets.annotation.refine import refine

            m = df.assign(**{c: "" for c in ("target", "new_category") if c not in df.columns})
            self._cache[key] = refine(m, self.split)
            log.info("mentions_%s.csv: ALTELE split on loading (run `rona-outlets annotate refine` to keep it)", source)
        return self._cache[key]

    def relations(self, source: str, include_controls: bool = False) -> pd.DataFrame:
        return _selected(self._load(S.RELATIONS, source), include_controls)

    def annotated(self, source: str) -> pd.DataFrame:
        df = self._load(S.ANNOTATED, source)
        for c in ("passages", "mentions", "controls"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
        return df

    def splits(self) -> pd.DataFrame:
        df = read_table(self.path(S.SPLITS), S.SPLITS)
        bad = sorted(set(df["split"]) - set(S.SPLIT_NAMES))
        if bad:
            raise DataError(f"splits.csv: unknown split(s) {bad}")
        return df

    @cached_property
    def sources(self) -> list[str]:
        pat = re.compile(r"^mentions_(.+)\.csv$")
        found = [m.group(1) for p in sorted(Path(self.data_dir).glob("mentions_*.csv")) if (m := pat.match(p.name))]
        return found

    def inventory(self) -> pd.DataFrame:
        rows = []
        for t in S.ALL:
            targets = [(t, s) for s in self.sources] if t.per_source else [(t, None)]
            if t.per_source and not self.sources:
                targets = [(t, "<source>")]
            for table, source in targets:
                p = self.path(table, source)
                n = count_rows(p) if p.exists() else np.nan
                rows.append({"file": p.name, "present": p.exists(), "rows": n, "contents": table.description})
        return pd.DataFrame(rows)
