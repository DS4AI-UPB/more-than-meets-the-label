"""Run the analyses in order and record what was run on what (results/manifest.json)."""

from __future__ import annotations

import json
import logging
import platform
import re
import time
from pathlib import Path

from rona_outlets import __version__
from rona_outlets.analyses import (
    agreement,
    calibration,
    classification,
    composition,
    macro_validation,
    models,
    nulls,
    primary,
    robustness,
    selection,
    simstudy,
    strata,
    style,
    themes,
    tone,
    topics,
    unsupervised,
    validation,
    vocabulary,
)
from rona_outlets.analyses.base import Analysis, Context, needs
from rona_outlets.config import Settings, as_dict
from rona_outlets.data import schema as S
from rona_outlets.utils.hashing import fingerprint, jsonable
from rona_outlets.utils.io import load_json

log = logging.getLogger("rona_outlets")


def _primary(ctx: Context) -> str | None:
    p = ctx.settings.models.primary
    return None if ctx.data.has(S.MENTIONS, p) else f"no mentions_{p}.csv in {ctx.data.data_dir}"


def _two_sources(ctx: Context) -> str | None:
    return None if len(ctx.data.sources) >= 2 else "needs mentions of at least two measuring models"


def _any_source(ctx: Context) -> str | None:
    return None if ctx.data.sources else "no mentions_<source>.csv"


ANALYSES: tuple[Analysis, ...] = (
    Analysis(
        "composition",
        "corpus and annotated articles: concentration in outlets",
        composition.missing,
        composition.run,
    ),
    Analysis(
        "classification",
        "lexical probe: random vs outlet-held-out evaluation, outlet identification",
        needs(S.ARTICLES),
        classification.run,
    ),
    Analysis("style", "fifteen style features, article and outlet level", needs(S.ARTICLES), style.run),
    Analysis(
        "vocabulary",
        "distinctive words, outlet signatures, similarity of word use",
        needs(S.ARTICLES),
        vocabulary.run,
    ),
    Analysis(
        "topics",
        "macro-category shares, article and outlet level, per specification",
        _primary,
        topics.run,
    ),
    Analysis(
        "tone",
        "negative share of mentions, mention and outlet level, per specification",
        _primary,
        tone.run,
    ),
    Analysis(
        "themes",
        "every theme of every system: categories, target themes, data-driven topics; outlet-level tests",
        themes.missing,
        themes.run,
    ),
    Analysis(
        "unsupervised",
        "do outlets separate by group without labels? PERMANOVA, clustering, assortativity over representations",
        unsupervised.missing,
        unsupervised.run,
    ),
    Analysis(
        "nulls",
        "minimum detectable effects and equivalence of the outlet-level tests",
        _primary,
        nulls.run,
    ),
    Analysis(
        "models",
        "the outlet-level tests with every measuring model",
        _any_source,
        models.run,
    ),
    Analysis(
        "selection",
        "passage-selection bias: the model's passages against random control passages",
        selection.missing,
        selection.run,
    ),
    Analysis(
        "macro_validation",
        "do the data group the categories as the macro-categories do",
        _primary,
        macro_validation.run,
    ),
    Analysis("agreement", "agreement between measuring models, by group", _two_sources, agreement.run),
    Analysis(
        "robustness",
        "jackknife over outlets, group definitions, clustering diagnostics",
        _primary,
        robustness.run,
    ),
    Analysis(
        "calibration",
        "Type I error and group-specific power of the outlet-level tests under the observed sizes and dispersions",
        _primary,
        calibration.run,
    ),
    Analysis(
        "simstudy",
        "general simulation study of the outlet-level tests: Type I error, power and coverage over a grid of designs",
        lambda ctx: None,
        simstudy.run,
    ),
    Analysis(
        "strata",
        "the mass-audience listed outlets (another data folder) against established and small listed outlets",
        strata.missing,
        strata.run,
    ),
    Analysis(
        "validation",
        "accuracy of the model's labels against hand labels, corrected shares",
        validation.missing,
        validation.run,
    ),
    Analysis(
        "primary",
        "the primary test of every hypothesis in one table, corrected within and across families",
        primary.missing,
        primary.run,
    ),
)
BY_NAME = {a.name: a for a in ANALYSES}
OPT_IN = frozenset({"simstudy"})


def _inputs(ctx: Context, name: str) -> list[Path]:
    d, s = ctx.data, ctx.settings
    base = [s.path("outlets")]
    tables = {
        "composition": [d.path(S.ARTICLES), d.path(S.ANNOTATED, s.models.primary)],
        "classification": [d.path(S.ARTICLES), d.path(S.SPLITS)],
        "style": [d.path(S.ARTICLES)],
        "vocabulary": [d.path(S.ARTICLES)],
        "validation": [d.data_dir / validation.LABELS_FILE, d.data_dir / validation.KEY_FILE],
    }
    if name == "simstudy":
        return base
    if name == "primary":
        return [p for p in Path(ctx.store.root).glob("*/*.csv") if p.parent.name != "primary"]
    if name in ("themes", "unsupervised"):
        fitted = [p for p in (Path(s.path("data")) / "themes").glob("*/*") if p.is_file()]
        return base + [d.path(S.MENTIONS, s.models.primary), d.path(S.ARTICLES)] + fitted
    if name in tables:
        return base + tables[name]
    mentions = [d.path(S.MENTIONS, src) for src in d.sources]
    return base + mentions + [d.path(S.PASSAGES), s.path("macro_categories"), s.path("taxonomy")]


def run(
    settings: Settings, only: list[str] | None = None, skip: list[str] | None = None, resume: bool = False
) -> dict[str, dict]:
    """Run the chosen analyses (all by default); one failing analysis does not stop the others."""
    unknown = sorted((set(only or []) | set(skip or [])) - set(BY_NAME))
    if unknown:
        raise ValueError(f"unknown analyses {unknown}; choose from {list(BY_NAME)}")
    ctx = Context.from_settings(settings)
    manifest_path = Path(ctx.store.root) / "manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {}
    runs = manifest.get("analyses", {})
    results = {}
    for a in ANALYSES:
        if (only and a.name not in only) or (skip and a.name in skip):
            continue
        if a.name in OPT_IN and not (only and a.name in only):
            continue
        missing = a.missing(ctx)
        if missing:
            log.info("%-16s skipped: %s", a.name, missing)
            results[a.name] = {"status": "skipped", "detail": missing}
            continue
        fp = fingerprint(_inputs(ctx, a.name), as_dict(settings))
        if resume and runs.get(a.name, {}).get("fingerprint") == fp and runs[a.name].get("status") == "ok":
            log.info("%-16s up to date", a.name)
            results[a.name] = runs[a.name]
            continue
        log.info("%-16s running (%s)", a.name, a.description)
        started = time.time()
        try:
            summary = a.run(ctx)
        except Exception as exc:
            log.exception("%s failed", a.name)
            results[a.name] = {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}
            continue
        status = "skipped" if "skipped" in summary else "ok"
        results[a.name] = {
            "status": status,
            "detail": summary,
            "fingerprint": fp,
            "seconds": round(time.time() - started, 1),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        log.info("%-16s %s in %.1fs: %s", a.name, status, time.time() - started, summary)
    runs.update(results)
    Path(ctx.store.root).mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            jsonable(
                {
                    "package": f"rona-outlets {__version__}",
                    "python": platform.python_version(),
                    "libraries": _versions(),
                    "settings": _without_local_paths(as_dict(settings), settings.root),
                    "analyses": runs,
                }
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return results


def _without_local_paths(settings: dict, root: Path) -> dict:
    """The settings as the manifest records them: paths inside the repository relative to it, paths outside it
    reduced to their last component, so that the manifest carries no path of the machine it was produced on."""
    root = Path(root).resolve()

    def fix(v):
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, str) and (Path(v).is_absolute() or re.match(r"^[A-Za-z]:[\\/]", v)):
            p = Path(v)
            try:
                return p.resolve().relative_to(root).as_posix()
            except ValueError:
                return f"<outside the repository>/{p.name}"
        return v

    return fix(settings)


def _versions() -> dict[str, str]:
    import importlib.metadata as md

    out = {}
    for lib in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyarrow"):
        try:
            out[lib] = md.version(lib)
        except md.PackageNotFoundError:
            out[lib] = "not installed"
    return out
