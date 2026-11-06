"""The outlet registry: which group each outlet belongs to and what is known about it."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RELIABLE = "reliable"
UNRELIABLE = "unreliable"
GROUPS = (RELIABLE, UNRELIABLE)

REQUIRED_COLUMNS = ("outlet", "group")
BOOLEAN_COLUMNS = ("agency", "non_news", "crawl_dated")


def _as_bool(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y")


@dataclass(frozen=True)
class OutletRegistry:
    table: pd.DataFrame

    @classmethod
    def from_csv(cls, path: str | Path) -> OutletRegistry:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        return cls.from_frame(df, source=str(path))

    @classmethod
    def of(cls, settings) -> OutletRegistry:
        return cls.from_csv(settings.path("outlets"))

    @classmethod
    def from_frame(cls, df: pd.DataFrame, source: str = "registry") -> OutletRegistry:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{source}: missing column(s) {missing}")
        df = df.copy()
        df["outlet"] = df["outlet"].str.strip().str.lower()
        if df["outlet"].duplicated().any():
            raise ValueError(f"{source}: duplicated outlets {sorted(df.loc[df['outlet'].duplicated(), 'outlet'])}")
        bad = sorted(set(df["group"]) - set(GROUPS))
        if bad:
            raise ValueError(f"{source}: unknown group(s) {bad}; use {GROUPS}")
        for c in BOOLEAN_COLUMNS:
            if c in df.columns:
                df[c] = df[c].map(_as_bool)
        return cls(df.set_index("outlet", drop=False))

    @property
    def outlets(self) -> list[str]:
        return list(self.table.index)

    def group_of(self, outlet: str) -> str:
        try:
            return self.table.at[outlet, "group"]
        except KeyError:
            raise KeyError(f"outlet {outlet!r} is not in the registry (config/outlets.csv)") from None

    def groups(self) -> dict[str, str]:
        return dict(zip(self.table.index, self.table["group"]))

    def flagged(self, column: str) -> list[str]:
        return self.select([f"@{column}"])

    def aliases(self, outlet: str) -> list[str]:
        if "aliases" not in self.table.columns:
            return []
        raw = self.table.at[outlet, "aliases"] if outlet in self.table.index else ""
        return [a.strip() for a in str(raw).split("|") if a.strip()]

    def _pick(self, selector: str) -> set[str]:
        s = selector.strip()
        if not s.startswith("@"):
            name = s.lower()
            if name not in self.table.index:
                raise KeyError(f"selector {selector!r}: outlet not in the registry")
            return {name}
        col, _, value = s[1:].partition("=")
        if col not in self.table.columns:
            raise KeyError(f"selector {selector!r}: no column {col!r} in the registry")
        values = self.table[col]
        if value:
            hit = values.astype(str).str.lower() == value.lower()
        elif values.dtype == bool:
            hit = values
        else:
            hit = values.astype(str).str.strip() != ""
        return set(self.table.index[hit.to_numpy()])

    def _known(self, selector: str) -> bool:
        if selector.startswith("@"):
            return selector[1:].partition("=")[0] in self.table.columns
        return selector.lower() in self.table.index

    def select(self, selectors: Sequence[str], strict: bool = True) -> list[str]:
        chosen: set[str] = set()
        if not strict:
            selectors = [x for x in selectors if self._known(x.lstrip("-").strip())]
        for sel in selectors:
            if sel.startswith("-"):
                name = sel[1:].strip().lower()
                if not name.startswith("@") and name not in self.table.index:
                    continue
                chosen -= self._pick(sel[1:])
            else:
                chosen |= self._pick(sel)
        return [o for o in self.table.index if o in chosen]

    def regroup(self, reliable: Sequence[str], unreliable: Sequence[str]) -> dict[str, str]:
        rel, unr = set(self.select(reliable)), set(self.select(unreliable))
        both = rel & unr
        if both:
            raise ValueError(f"outlets selected for both groups: {sorted(both)}")
        return {**{o: RELIABLE for o in rel}, **{o: UNRELIABLE for o in unr}}


def attach_group(
    df: pd.DataFrame, registry: OutletRegistry, column: str = "outlet", check: Iterable[str] = ("group",)
) -> pd.DataFrame:
    """Add the registry's group to a table with an outlet column."""
    groups = registry.groups()
    unknown = sorted(set(df[column]) - set(groups))
    if unknown:
        raise ValueError(f"outlets missing from the registry: {unknown}")
    out = df.copy()
    mapped = out[column].map(groups)
    for c in check:
        if c in out.columns:
            bad = out[c].astype(str) != mapped
            if bad.any():
                example = out.loc[bad, [column, c]].drop_duplicates().head(5).to_dict("records")
                raise ValueError(f"group column disagrees with the registry, e.g. {example}")
    out["group"] = mapped
    return out
