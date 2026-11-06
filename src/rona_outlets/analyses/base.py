"""What every analysis receives (Context) and how it declares itself (Analysis)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from rona_outlets.config import Settings
from rona_outlets.data.loaders import InputData, analytic_data
from rona_outlets.outlets import OutletRegistry
from rona_outlets.results import ResultStore
from rona_outlets.taxonomy import Taxonomy, read_split

log = logging.getLogger("rona_outlets")


def split_file(settings: Settings):
    return settings.path("other_split") if str(settings.paths.other_split) not in ("", ".") else None


def analysis_taxonomy(settings: Settings) -> Taxonomy:
    return Taxonomy.for_analyses(settings.path("macro_categories"), settings.path("taxonomy"), split_file(settings))


@dataclass
class Context:
    settings: Settings
    data: InputData
    taxonomy: Taxonomy
    store: ResultStore

    @property
    def registry(self) -> OutletRegistry:
        return self.data.registry

    @property
    def seed(self) -> int:
        return self.settings.seed

    @property
    def excluded(self) -> frozenset:
        return self.data.exclude

    def keep(self, df):
        return df[~df["outlet"].isin(self.excluded)] if self.excluded and "outlet" in df.columns else df

    @classmethod
    def from_settings(cls, settings: Settings) -> Context:
        registry = OutletRegistry.of(settings)
        return cls(
            settings=settings,
            data=analytic_data(settings, registry, split=read_split(split_file(settings))),
            taxonomy=analysis_taxonomy(settings),
            store=ResultStore(settings.path("results")),
        )


@dataclass(frozen=True)
class Analysis:
    name: str
    description: str
    missing: Callable[[Context], str | None]
    run: Callable[[Context], dict]


def needs(*tables) -> Callable[[Context], str | None]:

    def check(ctx: Context) -> str | None:
        absent = [t.filename() for t in tables if not ctx.data.has(t)]
        return f"missing {', '.join(absent)} in {ctx.data.data_dir}" if absent else None

    return check
