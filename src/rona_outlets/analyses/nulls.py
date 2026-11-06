"""RQ3: what the non-significant outlet-level tests rule out."""

from __future__ import annotations

import pandas as pd
from outletwise.power import PowerDesign, equivalence, minimum_detectable_effect

from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context
from rona_outlets.config import PowerSettings, Specification, as_dict

NAME = "nulls"
ALPHA = 0.05


def design(p: PowerSettings) -> PowerDesign:
    return PowerDesign(
        power=p.power, reps=p.reps, permutations=p.permutations, step=p.step, max_effect=p.max_effect, shift=p.shift
    )


def analyse(mentions: pd.DataFrame, ctx: Context, spec: Specification) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(MDE and equivalence per unit, the per-outlet counts they were computed from)."""
    p, seed, tax = ctx.settings.power, ctx.seed, ctx.taxonomy
    units = U.reporting_units(tax, spec)
    m = U.with_units(mentions, tax, spec)
    art = U.article_units(m, units)
    family = len(units)
    d = design(p)
    rows, used = [], []
    for i, unit in enumerate(units):
        row = {"unit": unit, "name": tax.name(unit)}
        for measure, frame, min_n, test, offset in (
            ("share", U.article_counts(art, unit), spec.min_outlet_articles, "mannwhitney", 0),
            ("neg", U.negative_counts(m, unit), spec.min_outlet_mentions, "permutation", 100),
        ):
            c = U.counts(frame, min_n)
            used.append(frame.assign(unit=unit, measure=measure, included=frame["n"] >= min_n))
            if not c.testable():
                continue
            for suffix, alpha in (("", ALPHA), ("_family", ALPHA / family)):
                r = minimum_detectable_effect(c, alpha, test, d, seed + offset + i)
                row[f"{measure}_mde{suffix}"] = r["mde"]
                row[f"{measure}_power_at_mde{suffix}"] = r["power_at_mde"]
            eq = equivalence(c, p.sesoi, p.ci_level, p.bootstrap, seed)
            if p.sesoi_relative > 0:
                base = c.pooled(False)
                margin = p.sesoi_relative * base
                row[f"{measure}_relative_margin"] = margin
                row[f"{measure}_equivalent_relative"] = bool(-margin < eq["ci_low"] and eq["ci_high"] < margin)
            row.update(
                {
                    f"{measure}_outlets_a": c.n_a,
                    f"{measure}_outlets_b": c.n_b,
                    f"{measure}_diff": c.pooled_difference(),
                    f"{measure}_ci_low": eq["ci_low"],
                    f"{measure}_ci_high": eq["ci_high"],
                    f"{measure}_equivalent": eq["equivalent"],
                    f"{measure}_bound": eq["bound"],
                }
            )
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(used, ignore_index=True) if used else pd.DataFrame()


def run(ctx: Context) -> dict:
    primary = ctx.settings.models.primary
    spec = ctx.settings.spec(ctx.settings.power.specification)
    t, counts = analyse(ctx.data.mentions(primary), ctx, spec)
    ctx.store.write(NAME, "power_equivalence", t)
    ctx.store.write(NAME, "outlet_counts", counts)
    ctx.store.write_json(NAME, "settings", {"specification": spec.name, **as_dict(ctx.settings.power)})
    out = {}
    for measure in ("share", "neg"):
        if f"{measure}_equivalent" in t:
            out[f"{measure}_equivalent"] = int(t[f"{measure}_equivalent"].fillna(False).astype(bool).sum())
    return out
