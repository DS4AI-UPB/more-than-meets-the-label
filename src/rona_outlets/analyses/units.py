"""From mentions to outlet-level measures: the step every topic and tone analysis shares."""

from __future__ import annotations

import pandas as pd
from outletwise.outlet_level import OutletCounts

from rona_outlets.config import Specification
from rona_outlets.outlets import UNRELIABLE
from rona_outlets.taxonomy import NO_MACRO, Taxonomy


def reporting_units(tax: Taxonomy, spec: Specification) -> tuple[str, ...]:
    return tax.units(spec.macros, spec.split_macros)


def with_units(mentions: pd.DataFrame, tax: Taxonomy, spec: Specification) -> pd.DataFrame:
    unit_of = tax.unit_of(spec.split_macros)
    return mentions.assign(unit=mentions["category"].map(unit_of).fillna(NO_MACRO))


def spec_mentions(mentions: pd.DataFrame, tax: Taxonomy, spec: Specification) -> pd.DataFrame:
    m = with_units(mentions, tax, spec)
    return m[m["unit"].isin(reporting_units(tax, spec))]


def spec_articles(
    m: pd.DataFrame, units: tuple[str, ...], passages: pd.DataFrame | None, spec: Specification, tax: Taxonomy
) -> pd.DataFrame:
    return article_units(m, units, passages, spec.fallback_to_suggested, tax.unit_of(spec.split_macros))


def article_units(
    mentions: pd.DataFrame,
    units: tuple[str, ...],
    passages: pd.DataFrame | None = None,
    fallback: bool = False,
    unit_of: dict[str, str] | None = None,
) -> pd.DataFrame:
    m = mentions[mentions["unit"].isin(units)]
    cnt = pd.crosstab(m["article_id"], m["unit"]).reindex(columns=list(units), fill_value=0)
    cnt = cnt[cnt.sum(axis=1) > 0]
    meta = m.groupby("article_id")[["outlet", "group"]].first()
    out = pd.DataFrame(
        {
            "article_id": cnt.index,
            "outlet": meta.loc[cnt.index, "outlet"].to_numpy(),
            "group": meta.loc[cnt.index, "group"].to_numpy(),
            "unit": cnt.idxmax(axis=1).to_numpy(),
            "mentions": cnt.sum(axis=1).to_numpy(),
            "unit_share": (cnt.max(axis=1) / cnt.sum(axis=1)).to_numpy(),
            "tied": (cnt.eq(cnt.max(axis=1), axis=0).sum(axis=1) > 1).to_numpy(),
        }
    )
    if fallback and passages is not None and len(passages):
        unit_of = unit_of or {}
        rest = passages[~passages["article_id"].isin(out["article_id"])].sort_values("passage_id", kind="stable")
        rows = []
        for article, g in rest.groupby("article_id", sort=True):
            first = g.iloc[0]
            suggested = [unit_of.get(c.strip()) for c in str(first["suggested_categories"]).split(";") if c.strip()]
            suggested = [u for u in suggested if u in units]
            rows.append(
                {
                    "article_id": article,
                    "outlet": first["outlet"],
                    "group": first["group"],
                    "unit": suggested[0] if suggested else NO_MACRO,
                    "mentions": 0,
                    "unit_share": float("nan"),
                    "tied": False,
                }
            )
        if rows:
            out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
        out = out[out["unit"] != NO_MACRO]
    return out.sort_values("article_id", kind="stable").reset_index(drop=True)


def article_fractions(
    mentions: pd.DataFrame,
    units: tuple[str, ...],
    passages: pd.DataFrame | None = None,
    fallback: bool = False,
    unit_of: dict[str, str] | None = None,
) -> pd.DataFrame:
    """One row per article: article_id, outlet, group and, per unit, the share of the article's mentions in it."""
    m = mentions[mentions["unit"].isin(units)]
    cnt = pd.crosstab(m["article_id"], m["unit"]).reindex(columns=list(units), fill_value=0)
    cnt = cnt[cnt.sum(axis=1) > 0]
    frac = cnt.div(cnt.sum(axis=1), axis=0)
    meta = m.groupby("article_id")[["outlet", "group"]].first()
    out = frac.join(meta).reset_index()
    if fallback:
        dom = article_units(mentions, units, passages, True, unit_of)
        extra = dom[dom["mentions"] == 0]
        if len(extra):
            onehot = pd.get_dummies(extra["unit"]).reindex(columns=list(units), fill_value=0).astype(float)
            out = pd.concat(
                [out, pd.concat([extra[["article_id", "outlet", "group"]], onehot], axis=1)], ignore_index=True
            )
    return out.sort_values("article_id", kind="stable").reset_index(drop=True)


def fraction_counts(fractions: pd.DataFrame, unit: str) -> pd.DataFrame:
    return (
        fractions.groupby("outlet")
        .agg(n=("article_id", "size"), k=(unit, "sum"), group=("group", "first"))
        .reset_index()
    )


def article_counts(articles: pd.DataFrame, unit: str) -> pd.DataFrame:
    base = articles.groupby("outlet").agg(n=("article_id", "size"), group=("group", "first"))
    k = articles[articles["unit"] == unit].groupby("outlet").size()
    return base.assign(k=k.reindex(base.index, fill_value=0)).reset_index()


def negative_counts(mentions: pd.DataFrame, unit: str) -> pd.DataFrame:
    g = mentions[mentions["unit"] == unit]
    return (
        g.assign(neg=(g["polarity"] == "negative").astype(int))
        .groupby("outlet")
        .agg(n=("neg", "size"), k=("neg", "sum"), group=("group", "first"))
        .reset_index()
    )


def counts(frame: pd.DataFrame, min_n: int) -> OutletCounts:
    return OutletCounts.from_frame(frame, group_b=UNRELIABLE).at_least(min_n)
