"""Which articles the model reads (``rona-outlets annotate plan``), and the folder of a run."""

from __future__ import annotations

import logging
import random
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from rona_outlets.annotation.annotator import Instrument
from rona_outlets.config import Settings
from rona_outlets.data import schema as S
from rona_outlets.files import unpacked_too_deep
from rona_outlets.outlets import OutletRegistry
from rona_outlets.utils.hashing import file_digest, stable_hash
from rona_outlets.utils.io import atomic_write_json, iter_jsonl, read_json
from rona_outlets.utils.provenance import stamp

log = logging.getLogger("rona_outlets")


class PlanError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunFolder:
    root: Path

    @classmethod
    def of(cls, settings: Settings, source: str | None = None) -> RunFolder:
        return cls(Path(settings.path("annotations")) / (source or settings.annotation.source))

    def passages_of(self, ids: set[str]) -> dict[str, list[dict]]:
        return {r["article_id"]: r["passages"] for r in self.records() if r["article_id"] in ids}

    @property
    def run_json(self) -> Path:
        return self.root / "run.json"

    @property
    def scope_csv(self) -> Path:
        return self.root / "scope.csv"

    @property
    def errors(self) -> Path:
        return self.root / "errors.jsonl"

    @property
    def parts(self) -> Path:
        return self.root / "parts"

    @property
    def progress(self) -> Path:
        return self.root / "progress"

    def part(self, shard: int, shards: int) -> Path:
        return self.parts / f"part-{shard:03d}-of-{shards:03d}.jsonl"

    def done_file(self, shard: int, shards: int) -> Path:
        return self.parts / f"done-{shard:03d}-of-{shards:03d}.txt"

    def part_files(self) -> list[Path]:
        return sorted(self.parts.glob("part-*.jsonl"))

    def done_ids(self) -> set[str]:
        done: set[str] = set()
        for f in sorted(self.parts.glob("done-*.txt")):
            done.update(line.strip() for line in f.read_text(encoding="utf-8").splitlines() if line.strip())
        return done

    def records(self) -> Iterator[dict]:
        last: dict[str, tuple[int, int]] = {}
        files = self.part_files()
        for i, f in enumerate(files):
            for j, r in enumerate(iter_jsonl(f)):
                if r.get("status") == "ok":
                    last[r["article_id"]] = (i, j)
        for i, f in enumerate(files):
            for j, r in enumerate(iter_jsonl(f)):
                if r.get("status") == "ok" and last.get(r["article_id"]) == (i, j):
                    yield r

    def scope(self) -> pd.DataFrame:
        if not self.scope_csv.exists():
            hint = unpacked_too_deep(self.scope_csv)
            raise PlanError(f"no plan in {self.root}" + (hint or ": run `rona-outlets annotate plan` first"))
        return pd.read_csv(self.scope_csv, dtype={"article_id": str, "outlet": str}, keep_default_na=False)

    def plan(self) -> dict:
        p = read_json(self.run_json)
        if not p:
            hint = unpacked_too_deep(self.scope_csv)
            raise PlanError(f"no plan in {self.root}" + (hint or ": run `rona-outlets annotate plan` first"))
        return p


def shard_of(article_id: str, shards: int) -> int:
    return stable_hash(article_id) % shards


def wants_control(seed: int, article_id: str, share: float) -> bool:
    return share > 0 and stable_hash(f"{seed}:control:{article_id}") / 2**64 < share


def spread_over_months(articles: pd.DataFrame, per_outlet: int, seed: int) -> pd.DataFrame:
    """At most `per_outlet` articles of each outlet, taken round-robin over months so the period is covered."""
    rng = random.Random(seed)
    picked = []
    for outlet in sorted(articles["outlet"].unique()):
        g = articles[articles["outlet"] == outlet]
        months: dict[str, list[int]] = {}
        for idx, date in zip(g.index, g.get("published_date", pd.Series("", index=g.index)).fillna("")):
            months.setdefault((date or "unknown")[:7], []).append(idx)
        for bucket in months.values():
            rng.shuffle(bucket)
        order, taken, i = sorted(months), [], 0
        while len(taken) < per_outlet and any(months[m] for m in order):
            if months[order[i % len(order)]]:
                taken.append(months[order[i % len(order)]].pop())
            i += 1
        picked += taken
    return articles.loc[sorted(picked)]


def corpus_identity(articles_csv: Path) -> dict:
    return {"file": articles_csv.name, "sha256": file_digest(articles_csv), "bytes": articles_csv.stat().st_size}


def plan(settings: Settings, force: bool = False) -> pd.DataFrame:
    """Write scope.csv and run.json for the configured source; returns the scope."""
    a = settings.annotation
    folder = RunFolder.of(settings)
    articles_csv = S.articles_path(settings)
    if not articles_csv.exists():
        raise PlanError(f"{articles_csv} not found: run `rona-outlets clean` first")
    if folder.run_json.exists() and not force:
        raise PlanError(
            f"{folder.root} already has a plan; it is kept so that running jobs stay consistent. Use another "
            "[annotation] source for a new instrument, or --force to replace the plan (finished articles are kept "
            "only if the instrument and the corpus are unchanged)"
        )
    cols = ["article_id", "outlet", "group", "word_count", "published_date"]
    df = pd.read_csv(articles_csv, dtype=str, keep_default_na=False, usecols=lambda c: c in cols)
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype(int)
    registry = OutletRegistry.of(settings)
    if a.outlets:
        keep = registry.select(a.outlets)
        df = df[df["outlet"].isin(keep)]
    if a.min_words:
        df = df[df["word_count"] >= a.min_words]
    if a.passages_from:
        other = RunFolder.of(settings, a.passages_from)
        done = other.done_ids()
        if not done:
            raise PlanError(
                f"[annotation] passages_from = {a.passages_from!r}, but {other.root} has no annotated article"
            )
        df = df[df["article_id"].isin(done)]
    if a.per_outlet:
        df = spread_over_months(df.reset_index(drop=True), a.per_outlet, settings.seed)
    df = df.sort_values("article_id", kind="stable").reset_index(drop=True)
    share = 0.0 if a.passages_from else a.passages.random_control_share
    df["random_control"] = [int(wants_control(settings.seed, x, share)) for x in df["article_id"]]
    scope = df[["article_id", "outlet", "group", "word_count", "random_control"]]

    ins = Instrument.from_settings(settings)
    folder.root.mkdir(parents=True, exist_ok=True)
    old = read_json(folder.run_json)
    new = {
        "source": a.source,
        **stamp(),
        "instrument": ins.identity,
        "corpus": corpus_identity(articles_csv),
        "scope": {
            "per_outlet": a.per_outlet,
            "min_words": a.min_words,
            "outlets": list(a.outlets),
            "random_control_share": share,
            "passages_from": a.passages_from,
            "seed": settings.seed,
            "articles": len(scope),
            "words": int(scope["word_count"].sum()),
        },
    }
    changed = old and (old.get("instrument") != new["instrument"] or old.get("corpus") != new["corpus"])
    if changed and folder.part_files():
        raise PlanError(f"{folder.root} holds outputs of another instrument or corpus; use a new [annotation] source")
    scope.to_csv(folder.scope_csv, index=False)
    atomic_write_json(folder.run_json, new)
    log.info(
        "plan: %d articles of %d outlets, %d with random control passages -> %s",
        len(scope),
        scope["outlet"].nunique(),
        int(scope["random_control"].sum()),
        folder.root,
    )
    return scope


def check_unchanged(settings: Settings, folder: RunFolder) -> None:
    planned = folder.plan()
    now = Instrument.from_settings(settings).identity
    if planned["instrument"] != now:
        diff = sorted(k for k in set(now) | set(planned["instrument"]) if now.get(k) != planned["instrument"].get(k))
        raise PlanError(
            f"the instrument differs from the plan of {folder.root} in {diff}: outputs would be mixed. Restore the "
            "settings, or use a new [annotation] source"
        )
    articles_csv = S.articles_path(settings)
    if planned["corpus"]["bytes"] != articles_csv.stat().st_size or (
        planned["corpus"]["sha256"] != file_digest(articles_csv)
    ):
        raise PlanError(f"{articles_csv} changed since the plan of {folder.root}: re-plan into a new source")


def describe_scope(scope: pd.DataFrame) -> pd.DataFrame:
    return (
        scope.groupby(["group", "outlet"])
        .agg(articles=("article_id", "size"), words=("word_count", "sum"), controls=("random_control", "sum"))
        .reset_index()
        .sort_values(["group", "articles"], ascending=[True, False])
    )


__all__ = ["PlanError", "RunFolder", "asdict", "check_unchanged", "describe_scope", "plan", "shard_of"]
