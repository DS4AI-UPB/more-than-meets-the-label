"""RQ2, topics: which macro-categories get more attention in one group, with the article and the outlet as unit."""

from __future__ import annotations

import numpy as np
import pandas as pd
from outletwise.effects import chi_square
from outletwise.multiple import holm

from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context
from rona_outlets.analyses.estimands import add_holm, outlet_tests
from rona_outlets.config import OutletTestSettings, Specification
from rona_outlets.outlets import GROUPS, RELIABLE, UNRELIABLE

NAME = "topics"


def article_level(articles: pd.DataFrame, units: tuple[str, ...]) -> tuple[pd.DataFrame, dict]:
    """Counts and shares per unit and group, the adjusted residual of each cell, and the chi-square test."""
    tab = pd.crosstab(articles["unit"], articles["group"]).reindex(
        index=[u for u in units if u in set(articles["unit"])], columns=list(GROUPS), fill_value=0
    )
    out = pd.DataFrame({"unit": tab.index})
    for g in GROUPS:
        out[f"articles_{g}"] = tab[g].to_numpy()
        out[f"share_{g}"] = (tab[g] / tab[g].sum()).to_numpy() if tab[g].sum() else np.nan
    chi = {}
    sub = tab[tab.sum(axis=1) > 0]
    if len(sub) >= 2 and (sub.sum(axis=0) > 0).all():
        res = chi_square(sub)
        resid = res.pop("residuals")
        for g in GROUPS:
            out[f"residual_{g}"] = out["unit"].map(resid[g])
        chi = res
    return out, chi


def outlet_level(
    articles: pd.DataFrame,
    units: tuple[str, ...],
    spec: Specification,
    s: OutletTestSettings,
    seed: int,
    frame_for=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, shares = [], []
    for unit in units:
        frame = frame_for(unit) if frame_for else U.article_counts(articles, unit)
        c = U.counts(frame, spec.min_outlet_articles)
        shares.append(
            pd.DataFrame(
                {
                    "outlet": c.outlet,
                    "group": np.where(c.is_b, UNRELIABLE, RELIABLE),
                    "unit": unit,
                    "articles": c.n,
                    "in_unit": c.k,
                    "share": c.shares,
                }
            )
        )
        rows.append({"unit": unit, **outlet_tests(c, s, seed)})
    t = add_holm(pd.DataFrame(rows), holm)
    return t, pd.concat(shares, ignore_index=True)


def analyse(mentions: pd.DataFrame, passages: pd.DataFrame | None, ctx: Context, spec: Specification) -> dict:
    """Everything for one specification and one measuring model; returns the tables (written by `run`)."""
    tax = ctx.taxonomy
    units = U.reporting_units(tax, spec)
    m = U.with_units(mentions, tax, spec)
    art = U.spec_articles(m, units, passages, spec, tax)
    art_table, chi = article_level(art, units)
    frame_for = None
    if spec.assignment == "fractional":
        frac = U.article_fractions(m, units, passages, spec.fallback_to_suggested, tax.unit_of(spec.split_macros))
        frame_for = lambda unit: U.fraction_counts(frac, unit)
    tests, shares = outlet_level(art, units, spec, ctx.settings.outlet_tests, ctx.seed, frame_for)
    counts = pd.concat(
        [(frame_for(u) if frame_for else U.article_counts(art, u)).assign(unit=u) for u in units], ignore_index=True
    )
    tests = art_table.merge(tests, on="unit", how="right")
    tests.insert(1, "name", tests["unit"].map(tax.name))
    counts = counts.rename(columns={"k": "in_unit", "n": "articles"})
    return {"articles": art, "tests": tests, "chi_square": chi, "outlet_shares": shares, "outlet_counts": counts}


def run(ctx: Context) -> dict:
    primary = ctx.settings.models.primary
    mentions = ctx.data.mentions(primary)
    passages = ctx.data.optional_passages()
    summary = {}
    for name in ctx.settings.topics.specifications:
        spec = ctx.settings.spec(name)
        if spec.fallback_to_suggested and passages is None:
            summary[name] = "skipped: passages.csv needed for fallback_to_suggested"
            continue
        r = analyse(mentions, passages, ctx, spec)
        ctx.store.write(NAME, f"{name}_tests", r["tests"])
        ctx.store.write(NAME, f"{name}_outlet_shares", r["outlet_shares"])
        ctx.store.write(NAME, f"{name}_outlet_counts", r["outlet_counts"])
        ctx.store.write(NAME, f"{name}_articles", r["articles"])
        ctx.store.write_json(NAME, f"{name}_chi_square", r["chi_square"])
        art = r["articles"]
        ctx.store.write_json(
            NAME,
            f"{name}_assignment",
            {
                "articles": len(art),
                "fallback_articles": int((art["mentions"] == 0).sum()),
                **{f"fallback_articles_{g}": int(((art["mentions"] == 0) & (art["group"] == g)).sum()) for g in GROUPS},
                **{f"tied_share_{g}": float(art.loc[art["group"] == g, "tied"].mean()) for g in GROUPS},
            },
        )
        t = r["tests"]
        summary[name] = t.loc[t.get("p_mean_student_holm", t["p_holm"]) < 0.05, "unit"].tolist()
    return {"holm_significant_typical_outlet": summary}
