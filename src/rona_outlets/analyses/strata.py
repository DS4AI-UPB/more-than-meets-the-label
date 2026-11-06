"""Listed outlets collected after the main corpus, as strata of their own."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rona_outlets.analyses import classification as C
from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context
from rona_outlets.analyses.robustness import _tests, measures, regrouped
from rona_outlets.data import schema as S
from rona_outlets.data.loaders import InputData
from rona_outlets.outlets import RELIABLE, UNRELIABLE
from rona_outlets.utils.sampling import cap_per_outlet

NAME = "strata"


def other_data(ctx: Context) -> InputData | None:
    st = ctx.settings.strata
    if not st.data:
        return None
    d = Path(st.data)
    d = d if d.is_absolute() else Path(ctx.settings.root) / d
    return InputData(d, ctx.registry, split=ctx.data.split) if d.exists() else None


def comparisons(ctx: Context, other: InputData) -> pd.DataFrame:
    primary, st = ctx.settings.models.primary, ctx.settings.strata
    spec = ctx.settings.spec(ctx.settings.robustness.specification)
    tax = ctx.taxonomy
    units = U.reporting_units(tax, spec)
    main = ctx.data.with_all_outlets()
    m = pd.concat([main.mentions(primary), other.mentions(primary)], ignore_index=True)
    m = U.spec_mentions(m, tax, spec)
    frames = [d.passages() for d in (main, other) if d.has(S.PASSAGES)] if spec.fallback_to_suggested else []
    passages = pd.concat(frames, ignore_index=True) if frames else None
    art = U.spec_articles(m, units, passages, spec, tax)
    residual = frozenset(tax.residual)
    rows = []
    for comp in st.comparisons:
        groups = ctx.registry.regroup(comp.reliable, comp.unreliable)
        t = _tests(
            measures(regrouped(m, groups), regrouped(art, groups), units, spec),
            ctx.settings.outlet_tests.permutations,
            ctx.seed,
            residual,
            exact=ctx.settings.outlet_tests.exact,
        )
        rows.append(
            t.assign(
                comparison=comp.name,
                group_a=comp.label_a,
                group_b=comp.label_b,
                outlets_a_total=sum(v == RELIABLE for v in groups.values()),
                outlets_b_total=sum(v == UNRELIABLE for v in groups.values()),
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def transfer(ctx: Context, other: InputData) -> pd.DataFrame:
    s = ctx.settings.classification
    train = C.prepare(ctx.data.articles(), s, ctx.seed)
    texts = C.variant_texts(train["text"], train["outlet"].unique(), "masked")
    model = C.make_classifier(s.max_features).fit(texts, C.labels(train))
    arts = other.articles()
    arts = cap_per_outlet(
        arts[["article_id", "outlet", "group"]].assign(text=C.probe_texts(arts)), s.per_outlet, ctx.seed
    )
    x = C.variant_texts(arts["text"], arts["outlet"].unique(), "masked")
    arts = arts.assign(pred=model.predict(x))
    out = arts.groupby(["group", "outlet"]).agg(articles=("pred", "size"), called_unreliable=("pred", "mean"))
    out = out.reset_index()
    strata = {o: st for st in ("mass", "late") for o in ctx.registry.select([f"@stratum={st}"], strict=False)}
    return out.assign(stratum=out["outlet"].map(strata).fillna(""))


def run(ctx: Context) -> dict:
    other = other_data(ctx)
    if other is None:
        return {"skipped": "no [strata] data folder (config/mass.toml: collect and annotate the mass-audience outlets)"}
    out = {}
    if other.has(S.MENTIONS, ctx.settings.models.primary):
        t = comparisons(ctx, other)
        ctx.store.write(NAME, "comparisons", t)
        out["comparisons"] = int(t["comparison"].nunique()) if len(t) else 0
    if other.has(S.ARTICLES) and ctx.data.has(S.ARTICLES):
        tr = transfer(ctx, other)
        ctx.store.write(NAME, "transfer", tr)
        out["called_unreliable_mean"] = float(np.round(tr["called_unreliable"].mean(), 3)) if len(tr) else None
    return out or {"skipped": "the [strata] data folder has no mentions or articles yet"}


def missing(ctx: Context) -> str | None:
    if not ctx.settings.strata.data:
        return "no [strata] data folder configured"
    return None if other_data(ctx) is not None else f"{ctx.settings.strata.data} does not exist yet"
